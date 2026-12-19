import copy
import fcntl
import math
import select
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from tf2_ros import Buffer, TransformListener
import yaml

from r550_sensor_timing import SensorTimingLog, sensor_fault


SHORT_SENSOR_TOPICS = {'scan': '/scan', 'odom': '/odom_combined', 'depth': '/r550/depth_obstacles', 'pose': '/amcl_pose'}
MIN_TURN_RAD_S = 0.10


class GoalRejected(RuntimeError):
    """A preflight rejection that leaves the navigation stack usable."""


class PlanningUnavailable(GoalRejected):
    """The planner or the information it needs is unavailable."""


def configure_cruise_controller(controller, local_costmap, speed):
    if not 0.10 <= speed <= 0.50:
        raise RuntimeError('R550_CRUISE_VX_MAX 必须在 0.10 到 0.50 m/s 之间。')
    cruise = copy.deepcopy(controller['FollowPath'])
    # A short lateral approach still needs a valid heading sample.
    cruise.update(forward_sampling_distance=0.20, angular_dist_threshold=0.40,
                  batch_size=800, vx_std=0.075)
    # Leave headroom for MPPI smoothing at the requested ceiling.
    cruise['vx_max'] = min(speed, 0.48)
    cruise['GoalAngleCritic']['threshold_to_consider'] = 0.20
    cruise['PathAngleCritic']['threshold_to_consider'] = 0.20
    cruise['GoalCritic']['threshold_to_consider'] = 0.65
    cruise['PathFollowCritic']['threshold_to_consider'] = 0.65
    # Leave room for the footprint within the rolling local costmap.
    costmap_radius = min(local_costmap.get('width', 5), local_costmap.get('height', 5)) / 2
    steps = math.floor((costmap_radius - 0.20) / (speed * cruise['model_dt']))
    if steps < 2:
        raise RuntimeError('局部代价地图过小，无法配置巡航控制器。')
    cruise['time_steps'] = min(cruise.get('time_steps', 56), steps)
    controller['CruisePath'] = cruise
    plugins = controller.setdefault('controller_plugins', ['FollowPath'])
    if 'CruisePath' not in plugins:
        plugins.append('CruisePath')


def main():
    home = Path.home()
    kit = Path(__file__).resolve().parent
    config = home / '.config/r550'
    state = home / '.local/state/r550/diagnostics'
    state.mkdir(parents=True, exist_ok=True)
    lock = (state / 'field_run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for device in ('/dev/wheeltec_controller', '/dev/wheeltec_lidar'):
        if not Path(device).exists() or subprocess.run(['fuser', device], capture_output=True).returncode != 1:
            raise RuntimeError(f'设备不存在或被占用：{device}。若开着旧定位窗口，先 Ctrl+C 退出。')
    run_dir = Path(tempfile.mkdtemp(prefix='field_', dir=state))
    print(f'日志：{run_dir}', flush=True)
    cfg = yaml.safe_load((config / 'r550_navigation_guard_050_v2.yaml').read_text())
    cfg['collision_monitor']['ros__parameters']['SlowZone']['slowdown_ratio'] = 0.8
    old_map = home / 'maps/r550_room_20261117_205100_table_closed_solid.yaml'
    m = yaml.safe_load(old_map.read_text())
    m.update(image=str((old_map.parent / m['image']).resolve(strict=True)), free_thresh=.196)
    map_yaml = run_dir / 'map.yaml'
    map_yaml.write_text(yaml.safe_dump(m))
    cfg['map_server']['ros__parameters']['yaml_filename'] = str(map_yaml)
    amcl = cfg['amcl']['ros__parameters']
    amcl['set_initial_pose'] = False
    amcl.pop('initial_pose', None)
    for k in list(amcl):
        if k.startswith('initial_pose.'):
            del amcl[k]
    cfg['planner_server']['ros__parameters']['GridBased'].update(allow_unknown=False, tolerance=0.0)
    cfg['global_costmap']['global_costmap']['ros__parameters']['track_unknown_space'] = True

    # Depth camera points are filtered and transformed into base_footprint by
    # r550_depth_obstacle_filter.py. Feed them to both the local costmap and the
    # final collision monitor so low obstacles are not dependent on the 2D scan.
    local_costmap = cfg['local_costmap']['local_costmap']['ros__parameters']
    depth_enabled = os.environ.get('R550_ENABLE_DEPTH_AVOIDANCE', '1') != '0'
    if depth_enabled:
        depth_topic = '/r550/depth_obstacles'
        voxel_layer = local_costmap.setdefault('voxel_layer', {})
        local_sources = voxel_layer.get('observation_sources', 'scan')
        if isinstance(local_sources, str):
            local_sources = local_sources.split()
        else:
            local_sources = list(local_sources)
        if 'depth_obstacles' not in local_sources:
            local_sources.append('depth_obstacles')
        voxel_layer['observation_sources'] = ' '.join(local_sources)
        voxel_layer['depth_obstacles'] = {
            'topic': depth_topic,
            'sensor_frame': 'camera_depth_optical_frame',
            'data_type': 'PointCloud2',
            'marking': True,
            'clearing': True,
            'min_obstacle_height': 0.12,
            'max_obstacle_height': 1.20,
            'obstacle_max_range': 3.0,
            'raytrace_max_range': 3.0,
            'observation_persistence': 0.0,
            'tf_filter_tolerance': 0.15,
        }

        collision = cfg['collision_monitor']['ros__parameters']
        collision_sources = collision.get('observation_sources', 'scan')
        if isinstance(collision_sources, str):
            collision_sources = collision_sources.split()
        else:
            collision_sources = list(collision_sources)
        if 'depth_obstacles' not in collision_sources:
            collision_sources.append('depth_obstacles')
        collision['observation_sources'] = collision_sources
        collision['depth_obstacles'] = {
            'type': 'pointcloud',
            'topic': depth_topic,
            'min_height': 0.12,
            'max_height': 1.20,
            'max_points': 12000,
        }

    controller = cfg['controller_server']['ros__parameters']
    speed_file = config / 'nav2_vx_max_mps'
    speed_setting = os.environ.get('R550_VX_MAX')
    if speed_setting is None:
        speed_setting = speed_file.read_text().strip() if speed_file.exists() else '0.22'
    normal_linear_speed = float(speed_setting)
    cruise_linear_speed = float(os.environ.get('R550_CRUISE_VX_MAX', '0.50'))
    cruise_angular_speed = float(os.environ.get('R550_WZ_MAX', '0.38'))
    heading_angular_speed = float(os.environ.get('R550_ROTATE_WZ', '0.34'))
    if not 0.10 <= normal_linear_speed <= 0.30:
        raise RuntimeError('R550_VX_MAX 必须在 0.10 到 0.30 m/s 之间。')
    if not 0.20 <= cruise_angular_speed <= 0.60:
        raise RuntimeError('R550_WZ_MAX 必须在 0.20 到 0.60 rad/s 之间。')
    if not 0.20 <= heading_angular_speed <= 0.55:
        raise RuntimeError('R550_ROTATE_WZ 必须在 0.20 到 0.55 rad/s 之间。')
    controller['FollowPath'].update(
        vx_max=normal_linear_speed,
        vx_min=0.,
        wz_max=cruise_angular_speed,
        rotate_to_heading_angular_vel=heading_angular_speed,
        batch_size=1000,
    )
    # The RK3588-class controller cannot reliably sustain a 20 Hz MPPI loop
    # while lidar, AMCL, costmaps, collision monitoring and the camera stream
    # are active. A 10 Hz loop is sufficient for the default 0.22 m/s profile and avoids
    # repeated "Failed to make progress" aborts caused by missed deadlines.
    controller['controller_frequency'] = 10.0
    # Pure turns only, upstream of collision_monitor. Zero always remains zero.
    controller['r550_min_turn_rad_s'] = MIN_TURN_RAD_S
    controller['failure_tolerance'] = 0.6
    controller['FollowPath']['model_dt'] = 0.1
    configure_cruise_controller(controller, local_costmap, cruise_linear_speed)
    controller['progress_checker']['required_movement_radius'] = .05
    controller['progress_checker']['movement_time_allowance'] = 45.0
    controller['general_goal_checker']['xy_goal_tolerance'] = .18
    controller['general_goal_checker']['yaw_goal_tolerance'] = .35
    cfg['behavior_server']['ros__parameters'].update(
        global_frame=local_costmap['global_frame'],
        max_rotational_vel=max(.40, cruise_angular_speed),
        min_rotational_vel=MIN_TURN_RAD_S,
    )
    params = run_dir / 'params.yaml'
    params.write_text(yaml.safe_dump(cfg))
    print(f'速度上限：普通导航 {normal_linear_speed:.2f} m/s，四房间巡航 {controller["CruisePath"]["vx_max"]:.2f} m/s。', flush=True)
    wav = kit.parent / 'arrival_finish.wav'
    if not wav.is_file():
        raise RuntimeError('终点音频缺失。')

    # Keep Ctrl+C/HUP handling here, so an active goal can be explicitly cancelled first.
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('r550_field_run')
    bt = Buffer()
    listener = TransformListener(bt, node)
    live = {}
    picked = []
    short_timing = None

    # Reuse the existing passive subscriptions so the safety graph is unchanged.
    speed_log = (run_dir / 'speed_chain.csv').open('w', buffering=1)
    speed_log.write('unix_s,request_mps,request_rad_s,filtered_mps,filtered_rad_s,odom_mps,odom_rad_s,request_age,filtered_age\n')
    last_log = 0.0

    def observe(key):
        def received(msg):
            nonlocal last_log
            now = time.monotonic()
            live[key] = (now, msg)
            if key == 'odom' and now-last_log >= .095 and not speed_log.closed:
                last_log = now
                req = live.get('requested_velocity')
                out = live.get('safe_velocity')
                if any(s and now-s[0] < 1.0 for s in (req,out)) or abs(msg.twist.twist.linear.x) > .01:
                    fields = [f'{time.time():.3f}']
                    for s in (req,out,(now,msg.twist.twist)):
                        if s and now-s[0] <= .35:
                            fields.extend((f'{s[1].linear.x:.4f}', f'{s[1].angular.z:.4f}'))
                        else:
                            fields.extend(('', ''))
                    fields.extend(f'{now-s[0]:.3f}' if s else '' for s in (req,out))
                    try:
                        speed_log.write(','.join(fields)+'\n')
                    except OSError:
                        speed_log.close()
            if short_timing and key in SHORT_SENSOR_TOPICS:
                short_timing.sample(SHORT_SENSOR_TOPICS[key], msg, now)
        return received
    node.create_subscription(LaserScan, '/scan', observe('scan'), qos_profile_sensor_data)
    node.create_subscription(Odometry, '/odom_combined', observe('odom'), qos_profile_sensor_data)
    if depth_enabled:
        node.create_subscription(PointCloud2, '/r550/depth_obstacles', observe('depth'), qos_profile_sensor_data)
    node.create_subscription(Twist, '/cmd_vel_nav', observe('requested_velocity'), qos_profile_sensor_data)
    node.create_subscription(Twist, '/cmd_vel', observe('safe_velocity'), qos_profile_sensor_data)
    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', observe('pose'), qos_profile_sensor_data)
    node.create_subscription(PoseStamped, '/r550_field_goal', picked.append, 10)
    nav = ActionClient(node, NavigateToPose, '/navigate_to_pose')
    plan = ActionClient(node, ComputePathToPose, '/compute_path_to_pose')
    initial_pose_pub = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
    children = []
    sending = active = None

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupted)

    def launch(name, *args):
        with (run_dir / (name+'.log')).open('wb') as log:
            children.append((name, subprocess.Popen(args, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)))

    def check_children():
        for name, child in children:
            if name != 'rviz' and child.poll() is not None:
                raise RuntimeError(f'{name} 已退出（{child.returncode}），见 {run_dir}/{name}.log')

    def wait(condition, seconds, error):
        deadline = None if seconds is None else time.monotonic() + seconds
        while True:
            check_children()
            answer = condition()
            if answer:
                return answer
            remaining = .15 if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(error)
            rclpy.spin_once(node, timeout_sec=min(.15, remaining))

    def terminal_line(prompt):
        print(prompt, end='', flush=True)
        wait(lambda: bool(select.select([sys.stdin], [], [], 0)[0]), None, '')
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError('终端已断开。')
        return line.strip()

    def future_result(future, seconds, error):
        wait(future.done, seconds, error)
        return future.result()

    def short_depth_ready():
        if not depth_enabled:
            return True
        now = time.monotonic()
        fault = sensor_fault(live.get('depth'), now, node.get_clock().now().nanoseconds, 1.0, 0.1)
        if fault and short_timing:
            short_timing.event('sensor_interruption', stage='short_depth_guard', limit_ms=1000,
                               sensors={SHORT_SENSOR_TOPICS['depth']: fault})
        return fault is None

    def pose_now():
        if any(k not in live or time.monotonic() - live[k][0] > 1.0 for k in ('scan','odom')):
            return None
        if 'pose' not in live:
            return None
        try:
            t = bt.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return None
        if abs((node.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds) > 2e9:
            return None
        return t.transform.translation

    def pose_now_full():
        if any(k not in live or time.monotonic() - live[k][0] > 1.0 for k in ('scan','odom')):
            return None
        if 'pose' not in live:
            return None
        try:
            t = bt.lookup_transform('map', 'base_footprint', Time())
        except Exception:
            return None
        if abs((node.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds) > 2e9:
            return None
        q = t.transform.rotation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        p = t.transform.translation
        return p.x, p.y, yaw

    def publish_initial_pose(x, y, yaw):
        def reference_stamp():
            now = time.monotonic()
            if any(k not in live or now - live[k][0] > 1.0 for k in ('scan', 'odom')):
                return None
            twist = live['odom'][1].twist.twist
            if math.hypot(twist.linear.x, twist.linear.y) >= 0.025 or abs(twist.angular.z) >= 0.04:
                return None
            if not initial_pose_pub.get_subscription_count():
                return None
            try:
                latest = bt.lookup_transform('odom_combined', 'base_footprint', Time())
                stamp = Time.from_msg(latest.header.stamp)
                if not stamp.nanoseconds or abs((node.get_clock().now() - stamp).nanoseconds) > 800_000_000:
                    return None
                # Seed AMCL with a recent transform already present in its buffer.
                stamp = stamp - Duration(seconds=0.12)
                return stamp.to_msg() if bt.can_transform('odom_combined', 'base_footprint', stamp) else None
            except Exception:
                return None

        try:
            stamp = wait(reference_stamp, 8.0, '未取得稳定雷达和里程计，未写入 P1 初始位姿。')
        except RuntimeError as exc:
            print(str(exc), flush=True)
            return
        message = PoseWithCovarianceStamped()
        message.header.frame_id = 'map'
        message.header.stamp = stamp
        covariance = [0.0] * 36
        covariance[0] = covariance[7] = 0.15 ** 2
        covariance[35] = math.radians(10.0) ** 2
        message.pose.covariance = covariance
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.pose.orientation.w = math.cos(yaw / 2.0)
        sent_at = time.monotonic()
        initial_pose_pub.publish(message)
        try:
            wait(lambda: 'pose' in live and live['pose'][0] >= sent_at, 4.0, 'P1 已发送，尚未收到 AMCL 新位姿。')
        except RuntimeError as exc:
            print(str(exc), flush=True)
            return
        print(f'AMCL 已更新 P1 初始位姿 ({x:.3f}, {y:.3f}, yaw={yaw:.3f})。', flush=True)

    def auto_short_pose(distance=0.5, direction=None):
        current = pose_now_full()
        if current is None:
            return None
        x, y, yaw = current
        heading = yaw if direction is None else direction
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = node.get_clock().now().to_msg()
        goal.pose.position.x = x + distance * math.cos(heading)
        goal.pose.position.y = y + distance * math.sin(heading)
        goal.pose.orientation.z = math.sin(heading / 2.0)
        goal.pose.orientation.w = math.cos(heading / 2.0)
        return goal

    def auto_exit_pose():
        current = pose_now_full()
        if current is None:
            return None
        goal_x, goal_y = -4.134, 7.966
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = node.get_clock().now().to_msg()
        goal.pose.position.x = goal_x
        goal.pose.position.y = goal_y
        goal.pose.orientation.z = 0.0
        goal.pose.orientation.w = 1.0
        return goal

    def wait_short_goal():
        while True:
            check_children()
            rclpy.spin_once(node, timeout_sec=.12)
            if picked:
                p = picked[-1]
                picked.clear()
                return p
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError('终端已断开。')
                answer = line.strip()
                if answer == 'SHORT':
                    try:
                        p = choose_auto_short_pose()
                    except PlanningUnavailable as exc:
                        print(f'自动短测选点停止：{exc} 定位保留，未发车。', flush=True)
                        continue
                    if p is None:
                        print('附近暂未找到可通行短测点；请调整车头或稍后再试，定位保留，未发车。', flush=True)
                        continue
                    print('已自动选择可通行的 0.3–0.75 m 短测点。', flush=True)
                    return p
                if answer == 'R':
                    continue
                if answer:
                    print('请输入 SHORT 自动生成 0.5 m 短测点，或在 RViz 点选目标。', flush=True)

    def wait_exit_goal():
        while True:
            check_children()
            rclpy.spin_once(node, timeout_sec=.12)
            if picked:
                p = picked[-1]
                picked.clear()
                return p
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError('终端已断开。')
                answer = line.strip()
                if answer == 'EXIT_AUTO':
                    p = auto_exit_pose()
                    if p is None:
                        print('定位尚未就绪，无法自动生成 P9 返程点；请稍后再试。', flush=True)
                        continue
                    try:
                        length = plan_route(p, 180)
                    except GoalRejected as exc:
                        print(f'P9 返程点预检失败：{exc} 请检查出口是否清空或改用 RViz 选点。', flush=True)
                        continue
                    print(f'P9 返程点预检通过，路径 {length:.2f} m。', flush=True)
                    print('已按固定地图坐标自动生成 P9 返程点。', flush=True)
                    return p
                if answer == 'R':
                    continue
                if answer:
                    print('可点击工作台“自动选择出口 P9”，或在 RViz 点选出口。', flush=True)

    def endpoints():
        pub = {e.node_name for e in node.get_publishers_info_by_topic('/cmd_vel')}
        sub = {e.node_name for e in node.get_subscriptions_info_by_topic('/cmd_vel')}
        prev = {e.node_name for e in node.get_publishers_info_by_topic('/cmd_vel_nav')}
        # This node observes the post-monitor command for short-test telemetry.
        return (pub == {'collision_monitor'} and 'wheeltec_robot' in sub
                and prev == {'controller_server', 'behavior_server'})

    def plan_route(pose, limit, *, deadline=math.inf):
        if not endpoints() or not pose_now():
            raise PlanningUnavailable('速度链路或定位不就绪。')
        if time.monotonic() >= deadline:
            raise PlanningUnavailable('自动选点超过 15 秒。')
        request = ComputePathToPose.Goal()
        request.goal = copy.deepcopy(pose)
        request.goal.header.stamp = node.get_clock().now().to_msg()
        request.use_start = False
        try:
            trial = future_result(
                plan.send_goal_async(request), min(4, deadline - time.monotonic()), '路径规划未应答。',
            )
        except RuntimeError as exc:
            raise PlanningUnavailable(str(exc)) from exc
        if not trial or not trial.accepted:
            raise PlanningUnavailable('规划器未接受目标。')
        pending = trial.get_result_async()
        try:
            result = future_result(pending, min(8, deadline - time.monotonic()), '路径规划超时。')
        except RuntimeError as exc:
            trial.cancel_goal_async()
            raise PlanningUnavailable(str(exc)) from exc
        if time.monotonic() >= deadline:
            raise PlanningUnavailable('自动选点超过 15 秒。')
        if not result or result.status != GoalStatus.STATUS_SUCCEEDED or not result.result.path.poses:
            raise GoalRejected('终点不可达或在障碍/未知区，不发车。')
        poses = result.result.path.poses
        length = sum(
            math.hypot(
                a.pose.position.x - b.pose.position.x,
                a.pose.position.y - b.pose.position.y,
            )
            for a, b in zip(poses, poses[1:])
        )
        if not math.isfinite(length) or (limit <= 25 and length > 1.0) or (limit > 25 and length > 15.):
            raise GoalRejected(f'规划路径过长（{length:.2f} m），已拒绝。')
        if not endpoints() or not pose_now():
            raise PlanningUnavailable('定位或速度链路失效。')
        return length

    def choose_auto_short_pose():
        current = pose_now_full()
        if current is None:
            return None
        base_yaw = current[2]
        offsets = (0, -15, 15, -30, 30, -45, 45, -60, 60, -75, 75, -90, 90, 180)
        deadline = time.monotonic() + 15.0
        for distance in (.50, .45, .40, .35):
            for offset in offsets:
                heading = base_yaw + math.radians(offset)
                candidate = auto_short_pose(distance, heading)
                if candidate is None:
                    raise PlanningUnavailable('自动选点期间失去定位。')
                try:
                    length = plan_route(candidate, 25, deadline=deadline)
                except PlanningUnavailable:
                    raise
                except GoalRejected:
                    continue
                print(
                    f'自动短测预检通过：距离 {distance:.2f} m，'
                    f'方向相对车头 {offset:+d}°，路径 {length:.2f} m。',
                    flush=True,
                )
                return candidate
        return None

    def drive(pose, limit):
        nonlocal active, sending
        short = limit <= 25
        length = plan_route(pose, limit)
        goal = NavigateToPose.Goal()
        goal.pose = pose
        goal.pose.header.stamp = node.get_clock().now().to_msg()
        if short:
            if not short_depth_ready():
                raise GoalRejected('深度避障数据超过 1 秒未更新，短测未发车。')
            behavior_tree = kit / 'r550_short_navigation.xml'
            if not behavior_tree.is_file():
                raise RuntimeError('0.5 m 短测行为树缺失。')
            goal.behavior_tree = str(behavior_tree)
            print('短测配置：单次规划，动作应答 300 ms，MPPI 每周期 1000 条候选轨迹。', flush=True)
            initial_odom = live['odom'][1].pose.pose.position
            target = pose.pose
            orientation = target.orientation
            target_yaw = math.atan2(
                2 * (orientation.w * orientation.z + orientation.x * orientation.y),
                1 - 2 * (orientation.y ** 2 + orientation.z ** 2),
            )
        print(f'导航启动，规划 {length:.2f} m。Ctrl+C 取消，紧急情况用实体急停。', flush=True)
        sending = nav.send_goal_async(goal)
        active = future_result(sending, 4, '导航目标接收状态超时。')
        sending = None
        if not active or not active.accepted:
            raise RuntimeError('导航目标未被接受。')
        pending = active.get_result_async()
        started = time.monotonic()
        deadline = started + limit
        next_report = started + 3.0
        lost_since = None

        def cancel_short(reason):
            nonlocal active
            active.cancel_goal_async()
            if short_timing:
                short_timing.event('goal_cancel_requested', message=reason)
            print(f'{reason} 已请求取消。', flush=True)
            terminal = future_result(pending, 4, '未确认短测动作已结束。')
            if terminal is None or terminal.status not in (
                GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED,
            ):
                raise RuntimeError('未确认短测动作已结束。')
            if short_timing:
                short_timing.event('goal_ended', status=terminal.status)
            active = None
            raise GoalRejected(f'{reason} 导航动作已结束。')

        while not pending.done():
            check_children()
            rclpy.spin_once(node, timeout_sec=.12)
            now = time.monotonic()
            if pending.done():
                break
            if now > deadline:
                if short:
                    cancel_short('25 秒内未完成短测。')
                raise RuntimeError('导航超时，请观察车辆。')
            if short and not short_depth_ready():
                cancel_short('深度避障数据超过 1 秒未更新。')
            if short and now >= next_report:
                next_report = now + 3.0
                odom_sample = live['odom'][1]
                odom = odom_sample.pose.pose.position
                odom_twist = odom_sample.twist.twist
                displacement = math.hypot(odom.x - initial_odom.x, odom.y - initial_odom.y)
                commands = []
                for key in ('requested_velocity', 'safe_velocity'):
                    latest = live.get(key)
                    if latest and now - latest[0] < 1.0:
                        twist = latest[1]
                        commands.append(f'({twist.linear.x:+.3f}, {twist.angular.z:+.3f})')
                    else:
                        commands.append('无新数据')
                location = pose_now_full()
                remaining = '目标位姿暂不可用'
                if location is not None:
                    distance = math.hypot(target.position.x - location[0], target.position.y - location[1])
                    yaw_error = math.degrees(math.remainder(target_yaw - location[2], math.tau))
                    remaining = f'剩余 {distance:.2f} m，朝向差 {yaw_error:+.0f}°'
                print(
                    f'短测进度 {now - started:.0f} s，里程计净位移 {displacement:.2f} m，'
                    f'{remaining}。前后速度 {commands[0]} / {commands[1]}，'
                    f'里程计速度 ({odom_twist.linear.x:+.3f}, {odom_twist.angular.z:+.3f})（m/s, rad/s）。',
                    flush=True,
                )
            if not pose_now():
                lost_since = lost_since or now
                if now - lost_since >= 1.0:
                    if short and short_timing:
                        faults = {}
                        for key in ('scan', 'odom'):
                            if key not in live or now - live[key][0] > 1.0:
                                fault = sensor_fault(live.get(key), now, node.get_clock().now().nanoseconds, 1.0, 0.1)
                                if fault:
                                    faults[SHORT_SENSOR_TOPICS[key]] = fault
                        if faults:
                            short_timing.event('sensor_interruption', stage='short_localization_guard',
                                               limit_ms=1000, sensors=faults)
                        else:
                            short_timing.event('localization_unavailable', transform='map -> base_footprint')
                    raise RuntimeError('定位、雷达或里程计数据中断，取消导航。')
            else:
                lost_since = None
        result = pending.result()
        active = None
        if short and result is not None and result.status in (
            GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED,
        ):
            raise GoalRejected(f'短测动作已结束，Nav2 状态 {result.status}。')
        if not result or result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f'导航未成功（状态 {getattr(result,"status",None)}），不播报。')
        print('Nav2 到达成功。', flush=True)

    try:
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=.15)
        allowed_startup_nodes = {
            node.get_name().lstrip('/'),
            'r550_workbench_status_probe',
            'camera',
            'camera/camera',
            'r550_ssh_jpeg_source',
        }
        unexpected_nodes = {
            name
            for name in node.get_node_names()
            if name.lstrip('/') not in allowed_startup_nodes
            and not name.lstrip('/').startswith('_ros2cli_daemon_')
        }
        if unexpected_nodes:
            raise RuntimeError(
                '车端隔离域中已有其他 ROS 节点：'
                + ', '.join(sorted(unexpected_nodes))
            )
        launch('model','ros2','launch',str(home/'robocup_nav/scripts/r550_model.launch.py'))
        # Small point transforms run faster without a BLAS worker pool competing with Nav2.
        launch('depth_filter', 'env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1',
               'python3', str(kit/'r550_depth_obstacle_filter.py'),
               '--ros-args', '-p', 'publish_period:=0.25', '-p', 'max_points:=2000', '-p', 'voxel_size:=0.15')
        launch('lidar','ros2','launch','turn_on_wheeltec_robot','wheeltec_lidar.launch.py')
        launch('base','ros2','launch','turn_on_wheeltec_robot','base_serial.launch.py')
        launch('ekf','ros2','launch','turn_on_wheeltec_robot','wheeltec_ekf.launch.py','carto_slam:=false')
        launch('map_server','/opt/ros/humble/lib/nav2_map_server/map_server','--ros-args','--params-file',str(params))
        launch('amcl','/opt/ros/humble/lib/nav2_amcl/amcl','--ros-args','--params-file',str(params))
        launch('localization','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=lifecycle_manager_localization','-p','autostart:=true','-p','node_names:=[map_server, amcl]')
        launch('rviz','rviz2','-d',str(kit/'field.rviz'))
        print('RViz 打开后，保持车不动，用 2D Pose Estimate 对齐车位、车头和墙体。可以反复调整，不计时。', flush=True)
        while True:
            answer = terminal_line(
                '对齐后输入 READY；若车已放在 P1，可输入 POSE_P1 一键定位（Ctrl+C 退出）：\n'
            )
            if answer == 'POSE_P1':
                publish_initial_pose(0.122, 1.314, 1.808)
                continue
            if answer != 'READY':
                continue
            if pose_now() is not None:
                break
            print('还没收到有效定位。检查 RViz 中雷达点是否显示，再输入 READY。', flush=True)
        for name, child in children:
            if name == 'rviz' and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGINT)
                    child.wait(timeout=3.)
                    print('RViz 已关闭，车端算力优先用于定位、避障和导航。', flush=True)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        turn_dir = home / '.local/share/r550_turn_floor'
        prefix = []
        if (turn_dir / 'libcontroller_server_core.so').is_file():
            libs = os.pathsep.join(filter(None, (str(turn_dir), os.environ.get('LD_LIBRARY_PATH'))))
            prefix = ['env', 'LD_LIBRARY_PATH='+libs]
            print(f'原地转向请求下限 {MIN_TURN_RAD_S:.2f} rad/s，避障仍可减速或停车。', flush=True)
        else:
            print('缺少原地旋转控制库，沿用原版路径控制器，仅 Spin 动作应用下限。', flush=True)
        launch('navigation',*prefix,'ros2','launch',str(config/'r550_navigation_guard_v2.launch.py'),'params_file:='+str(params),'use_composition:=False','use_sim_time:=False','autostart:=True')
        services = {name:node.create_client(GetState,'/'+name+'/get_state') for name in
            ('map_server','amcl','collision_monitor','planner_server','controller_server','bt_navigator','behavior_server')}
        wait(lambda: all(c.service_is_ready() for c in services.values()), 30, '导航或定位服务未启动。')
        until = time.monotonic() + 60
        for name,c in services.items():
            while time.monotonic() < until:
                future = c.call_async(GetState.Request())
                retry_at = min(until, time.monotonic() + 5)
                wait(
                    lambda: future.done() or time.monotonic() >= retry_at,
                    until - time.monotonic() + .15,
                    f'{name} 未激活。',
                )
                if not future.done():
                    c.remove_pending_request(future)
                    continue
                result = future.result()
                if result and result.current_state.label == 'active':
                    break
                time.sleep(.2)
            else:
                raise RuntimeError(f'{name} 未激活。')
        wait(lambda: nav.server_is_ready() and plan.server_is_ready(), 5, '导航动作未就绪。')
        wait(endpoints, 8, '速度链路不匹配：'+str([(e.node_name,e.topic_type) for e in node.get_subscriptions_info_by_topic('/cmd_vel')]))
        picked.clear()
        print('导航已就绪。可点击工作台“自动0.5m短测”，或在 RViz 用 2D Goal Pose 点选前方空地；选点不计时。', flush=True)
        for short in (True, False):
            if not short:
                # Discard clicks queued while the short test was in progress.
                for _ in range(12):
                    rclpy.spin_once(node,timeout_sec=.02)
                picked.clear()
                print('短测结束。全程清场后，可在工作台点击“自动选择出口 P9”，或输入 EXIT_AUTO；也可在 RViz 点选 P9≈(-4.13, 7.97)。', flush=True)
            while True:
                p = wait_short_goal() if short else wait_exit_goal()
                if not short:
                    picked.clear()
                q = pose_now()
                if not q or p.header.frame_id != 'map':
                    print('定位或目标坐标系暂不可用，未发车。确认雷达与地图对齐后，请重新点选目标。', flush=True)
                    continue
                point = p.pose.position
                d = math.hypot(q.x-point.x,q.y-point.y)
                if short and not .30 <= d <= .75:
                    print(f'短测点实测距离 {d:.2f} m，须在 0.30–0.75 m 内。请在 RViz 重选约 0.5 m 的空地；定位保留，未发车。', flush=True)
                    continue
                if not short and math.hypot(point.x+4.134,point.y-7.966) > .7:
                    print('选点偏离 P9 超过 0.7 m。请核对出口后重选；定位保留，未发车。', flush=True)
                    continue
                try:
                    preview_length = plan_route(p, 25 if short else 180)
                except GoalRejected as exc:
                    print(f'目标预检失败：{exc} 定位保留，未发车，请重新选择。', flush=True)
                    picked.clear()
                    continue
                confirm = 'GO' if short else 'EXIT'
                print(
                    f'目标 ({point.x:.2f}, {point.y:.2f})，直线 {d:.2f} m，'
                    f'规划 {preview_length:.2f} m。确认通道无人且能实体急停后，'
                    f'输入 {confirm} 并回车；输入 R 可重选，Ctrl+C 退出。',
                    flush=True,
                )
                while True:
                    answer = terminal_line('> ')
                    if answer in (confirm, 'R'):
                        break
                    print(f'未发车。输入 {confirm} 确认，R 重选，或 Ctrl+C 退出。', flush=True)
                if answer == 'R':
                    picked.clear()
                    print('请在 RViz 重新点选目标。', flush=True)
                    continue
                # The terminal confirmation applies only to the coordinates printed above.
                # Ignore any other clicks received while waiting for confirmation.
                picked.clear()
                if short:
                    short_timing = SensorTimingLog(run_dir / 'short_sensor_timing.jsonl')
                    print(f'短测传感器日志 {short_timing.path}', flush=True)
                    short_timing.event('short_started', target_x=point.x, target_y=point.y)
                try:
                    drive(p, 25 if short else 180)
                    if short_timing:
                        short_timing.event('short_succeeded')
                except GoalRejected as exc:
                    if short_timing:
                        short_timing.event('short_rejected', message=str(exc))
                    print(f'目标执行未完成：{exc} 定位保留，请重新选择。', flush=True)
                    picked.clear()
                    if short:
                        print('导航已就绪。确认小车已停稳，再重新选择短测点。', flush=True)
                    else:
                        print('短测结束。确认小车已停稳，再重新选择出口目标。', flush=True)
                    continue
                except (Exception, KeyboardInterrupt) as exc:
                    if short_timing:
                        short_timing.event('short_stopped', message=str(exc) or '已取消')
                    raise
                finally:
                    if short_timing and active is None and sending is None:
                        short_timing.close()
                        short_timing = None
                break
        subprocess.run(['aplay','-q','-D','plughw:CARD=Device,DEV=0',str(wav)], check=True, timeout=12)
        print('出口到达；车载 USB 音箱播报完成。', flush=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        try:
            if active is None and sending is not None:
                rclpy.spin_until_future_complete(node, sending, timeout_sec=1.)
                if not sending.done():
                    raise RuntimeError('未收到导航目标的受理状态')
                active = sending.result()
            if active is not None and active.accepted:
                terminal = active.get_result_async()
                active.cancel_goal_async()
                rclpy.spin_until_future_complete(node, terminal, timeout_sec=2.)
                final = terminal.result() if terminal.done() else None
                if final is None or final.status not in (
                    GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED,
                ):
                    raise RuntimeError('未收到导航动作的结束状态')
                if short_timing:
                    short_timing.event('goal_ended', status=final.status)
                print('导航动作已结束。请现场确认车已停。', flush=True)
        except Exception as exc:
            print(f'取消状态未确认：{exc}；请用实体急停。',flush=True)
        if short_timing:
            short_timing.close()
        for _, child in reversed(children):
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        for _, child in reversed(children):
            if child.poll() is None:
                try:
                    child.wait(timeout=3.)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f'流程停止：{exc or "已取消"}',file=sys.stderr,flush=True)
        sys.exit(1)
