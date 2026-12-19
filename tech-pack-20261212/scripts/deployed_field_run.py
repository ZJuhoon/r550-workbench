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


class GoalRejected(RuntimeError):
    """A preflight rejection that leaves the navigation stack usable."""


class PlanningUnavailable(GoalRejected):
    """The planner or the information it needs is unavailable."""


def configure_cruise_controller(controller, local_costmap, speed):
    if not 0.10 <= speed <= 0.50:
        raise RuntimeError('R550_CRUISE_VX_MAX å¿…é¡»åœ¨ 0.10 åˆ° 0.50 m/s ä¹‹é—´ã€‚')
    cruise = copy.deepcopy(controller['FollowPath'])
    cruise['vx_max'] = speed
    # Straight-line cruise floor: long legs must not crawl. Only the cruise
    # controller gets a positive vx_min; FollowPath (short test / single goal)
    # keeps vx_min=0 so the goal approach can still stop cleanly.
    floor = float(os.environ.get('R550_CRUISE_VX_MIN', '0.0'))
    if not 0.0 <= floor < speed:
        raise RuntimeError('R550_CRUISE_VX_MIN å¿…é¡»åœ¨ 0.0 åˆ°å·¡èˆªé€Ÿåº¦ä¹‹é—´ã€‚')
    cruise['vx_min'] = floor
    # Leave room for the footprint within the rolling local costmap.
    costmap_radius = min(local_costmap.get('width', 5), local_costmap.get('height', 5)) / 2
    steps = math.floor((costmap_radius - 0.20) / (speed * cruise['model_dt']))
    if steps < 2:
        raise RuntimeError('å±€éƒ¨ä»£ä»·åœ°å›¾è¿‡å°ï¼Œæ— æ³•é…ç½®å·¡èˆªæŽ§åˆ¶å™¨ã€‚')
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
            raise RuntimeError(f'è®¾å¤‡ä¸å­˜åœ¨æˆ–è¢«å ç”¨ï¼š{device}ã€‚è‹¥å¼€ç€æ—§å®šä½çª—å£ï¼Œå…ˆ Ctrl+C é€€å‡ºã€‚')
    run_dir = Path(tempfile.mkdtemp(prefix='field_', dir=state))
    print(f'æ—¥å¿—ï¼š{run_dir}', flush=True)
    cfg = yaml.safe_load((config / 'r550_navigation_guard_050_v2.yaml').read_text())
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

    # SlowZone used to scale the command to 45%, which turned a 0.50 m/s cruise
    # command into 0.22 m/s for most of the venue. 0.85 keeps a mild caution
    # while still allowing ~0.43 m/s. StopZone (0.80 m) is NOT changed.
    collision_cfg = cfg['collision_monitor']['ros__parameters']
    slow_zone = collision_cfg.get('SlowZone')
    if isinstance(slow_zone, dict):
        slow_zone['slowdown_ratio'] = 0.85

    controller = cfg['controller_server']['ros__parameters']
    speed_file = config / 'nav2_vx_max_mps'
    speed_setting = os.environ.get('R550_VX_MAX')
    if speed_setting is None:
        speed_setting = speed_file.read_text().strip() if speed_file.exists() else '0.50'
    normal_linear_speed = float(speed_setting)
    cruise_linear_speed = float(os.environ.get('R550_CRUISE_VX_MAX', '0.50'))
    cruise_angular_speed = float(os.environ.get('R550_WZ_MAX', '0.38'))
    heading_angular_speed = float(os.environ.get('R550_ROTATE_WZ', '0.34'))
    if not 0.10 <= normal_linear_speed <= 0.60:
        raise RuntimeError('R550_VX_MAX å¿…é¡»åœ¨ 0.10 åˆ° 0.60 m/s ä¹‹é—´ã€‚')
    if not 0.20 <= cruise_angular_speed <= 0.60:
        raise RuntimeError('R550_WZ_MAX å¿…é¡»åœ¨ 0.20 åˆ° 0.60 rad/s ä¹‹é—´ã€‚')
    if not 0.20 <= heading_angular_speed <= 0.55:
        raise RuntimeError('R550_ROTATE_WZ å¿…é¡»åœ¨ 0.20 åˆ° 0.55 rad/s ä¹‹é—´ã€‚')
    controller['FollowPath'].update(
        vx_max=normal_linear_speed,
        vx_min=0.,
        wz_max=cruise_angular_speed,
        rotate_to_heading_angular_vel=heading_angular_speed,
        batch_size=600,
        # Keep the same look-ahead distance as the previous 0.22 m/s profile:
        # 26 steps x 0.1 s x 0.50 m/s = 1.30 m, inside the 3 m rolling costmap.
        time_steps=26,
    )
    # The RK3588-class controller cannot reliably sustain a 20 Hz MPPI loop
    # while lidar, AMCL, costmaps, collision monitoring and the camera stream
    # are active. A 10 Hz loop is sufficient for the 0.50 m/s profile and avoids
    # repeated "Failed to make progress" aborts caused by missed deadlines.
    controller['controller_frequency'] = 10.0
    controller['failure_tolerance'] = 0.6
    controller['FollowPath']['model_dt'] = 0.1
    configure_cruise_controller(controller, local_costmap, cruise_linear_speed)
    controller['progress_checker']['required_movement_radius'] = .05
    controller['progress_checker']['movement_time_allowance'] = 45.0
    controller['general_goal_checker']['xy_goal_tolerance'] = .18
    controller['general_goal_checker']['yaw_goal_tolerance'] = .35
    cfg['behavior_server']['ros__parameters'].update(
        max_rotational_vel=max(.40, cruise_angular_speed),
        min_rotational_vel=.12,
    )
    params = run_dir / 'params.yaml'
    params.write_text(yaml.safe_dump(cfg))
    print(f'é€Ÿåº¦ä¸Šé™ï¼šæ™®é€šå¯¼èˆª {normal_linear_speed:.2f} m/sï¼Œå››æˆ¿é—´å·¡èˆª {cruise_linear_speed:.2f} m/sã€‚', flush=True)
    wav = kit.parent / 'arrival_finish.wav'
    if not wav.is_file():
        raise RuntimeError('ç»ˆç‚¹éŸ³é¢‘ç¼ºå¤±ã€‚')

    # Keep Ctrl+C/HUP handling here, so an active goal can be explicitly cancelled first.
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('r550_field_run')
    bt = Buffer()
    listener = TransformListener(bt, node)
    live = {}
    picked = []
    short_timing = None

    def observe(key):
        def received(msg):
            now = time.monotonic()
            live[key] = (now, msg)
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
                raise RuntimeError(f'{name} å·²é€€å‡ºï¼ˆ{child.returncode}ï¼‰ï¼Œè§ {run_dir}/{name}.log')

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
            raise RuntimeError('ç»ˆç«¯å·²æ–­å¼€ã€‚')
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
            stamp = wait(reference_stamp, 8.0, 'æœªå–å¾—ç¨³å®šé›·è¾¾å’Œé‡Œç¨‹è®¡ï¼Œæœªå†™å…¥ P1 åˆå§‹ä½å§¿ã€‚')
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
            wait(lambda: 'pose' in live and live['pose'][0] >= sent_at, 4.0, 'P1 å·²å‘é€ï¼Œå°šæœªæ”¶åˆ° AMCL æ–°ä½å§¿ã€‚')
        except RuntimeError as exc:
            print(str(exc), flush=True)
            return
        print(f'AMCL å·²æ›´æ–° P1 åˆå§‹ä½å§¿ ({x:.3f}, {y:.3f}, yaw={yaw:.3f})ã€‚', flush=True)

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
                    raise RuntimeError('ç»ˆç«¯å·²æ–­å¼€ã€‚')
                answer = line.strip()
                if answer == 'SHORT':
                    try:
                        p = choose_auto_short_pose()
                    except PlanningUnavailable as exc:
                        print(f'è‡ªåŠ¨çŸ­æµ‹é€‰ç‚¹åœæ­¢ï¼š{exc} å®šä½ä¿ç•™ï¼Œæœªå‘è½¦ã€‚', flush=True)
                        continue
                    if p is None:
                        print('é™„è¿‘æš‚æœªæ‰¾åˆ°å¯é€šè¡ŒçŸ­æµ‹ç‚¹ï¼›è¯·è°ƒæ•´è½¦å¤´æˆ–ç¨åŽå†è¯•ï¼Œå®šä½ä¿ç•™ï¼Œæœªå‘è½¦ã€‚', flush=True)
                        continue
                    print('å·²è‡ªåŠ¨é€‰æ‹©å¯é€šè¡Œçš„ 0.3â€“0.75 m çŸ­æµ‹ç‚¹ã€‚', flush=True)
                    return p
                if answer == 'R':
                    continue
                if answer:
                    print('è¯·è¾“å…¥ SHORT è‡ªåŠ¨ç”Ÿæˆ 0.5 m çŸ­æµ‹ç‚¹ï¼Œæˆ–åœ¨ RViz ç‚¹é€‰ç›®æ ‡ã€‚', flush=True)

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
                    raise RuntimeError('ç»ˆç«¯å·²æ–­å¼€ã€‚')
                answer = line.strip()
                if answer == 'EXIT_AUTO':
                    p = auto_exit_pose()
                    if p is None:
                        print('å®šä½å°šæœªå°±ç»ªï¼Œæ— æ³•è‡ªåŠ¨ç”Ÿæˆ P9 è¿”ç¨‹ç‚¹ï¼›è¯·ç¨åŽå†è¯•ã€‚', flush=True)
                        continue
                    try:
                        length = plan_route(p, 180)
                    except GoalRejected as exc:
                        print(f'P9 è¿”ç¨‹ç‚¹é¢„æ£€å¤±è´¥ï¼š{exc} è¯·æ£€æŸ¥å‡ºå£æ˜¯å¦æ¸…ç©ºæˆ–æ”¹ç”¨ RViz é€‰ç‚¹ã€‚', flush=True)
                        continue
                    print(f'P9 è¿”ç¨‹ç‚¹é¢„æ£€é€šè¿‡ï¼Œè·¯å¾„ {length:.2f} mã€‚', flush=True)
                    print('å·²æŒ‰å›ºå®šåœ°å›¾åæ ‡è‡ªåŠ¨ç”Ÿæˆ P9 è¿”ç¨‹ç‚¹ã€‚', flush=True)
                    return p
                if answer == 'R':
                    continue
                if answer:
                    print('å¯ç‚¹å‡»å·¥ä½œå°â€œè‡ªåŠ¨é€‰æ‹©å‡ºå£ P9â€ï¼Œæˆ–åœ¨ RViz ç‚¹é€‰å‡ºå£ã€‚', flush=True)

    def endpoints():
        pub = {e.node_name for e in node.get_publishers_info_by_topic('/cmd_vel')}
        sub = {e.node_name for e in node.get_subscriptions_info_by_topic('/cmd_vel')}
        prev = {e.node_name for e in node.get_publishers_info_by_topic('/cmd_vel_nav')}
        # This node observes the post-monitor command for short-test telemetry.
        return (pub == {'collision_monitor'} and sub - {node.get_name()} == {'wheeltec_robot'}
                and prev == {'controller_server', 'behavior_server'})

    def plan_route(pose, limit, *, deadline=math.inf):
        if not endpoints() or not pose_now():
            raise PlanningUnavailable('é€Ÿåº¦é“¾è·¯æˆ–å®šä½ä¸å°±ç»ªã€‚')
        if time.monotonic() >= deadline:
            raise PlanningUnavailable('è‡ªåŠ¨é€‰ç‚¹è¶…è¿‡ 15 ç§’ã€‚')
        request = ComputePathToPose.Goal()
        request.goal = copy.deepcopy(pose)
        request.goal.header.stamp = node.get_clock().now().to_msg()
        request.use_start = False
        try:
            trial = future_result(
                plan.send_goal_async(request), min(4, deadline - time.monotonic()), 'è·¯å¾„è§„åˆ’æœªåº”ç­”ã€‚',
            )
        except RuntimeError as exc:
            raise PlanningUnavailable(str(exc)) from exc
        if not trial or not trial.accepted:
            raise PlanningUnavailable('è§„åˆ’å™¨æœªæŽ¥å—ç›®æ ‡ã€‚')
        pending = trial.get_result_async()
        try:
            result = future_result(pending, min(8, deadline - time.monotonic()), 'è·¯å¾„è§„åˆ’è¶…æ—¶ã€‚')
        except RuntimeError as exc:
            trial.cancel_goal_async()
            raise PlanningUnavailable(str(exc)) from exc
        if time.monotonic() >= deadline:
            raise PlanningUnavailable('è‡ªåŠ¨é€‰ç‚¹è¶…è¿‡ 15 ç§’ã€‚')
        if not result or result.status != GoalStatus.STATUS_SUCCEEDED or not result.result.path.poses:
            raise GoalRejected('ç»ˆç‚¹ä¸å¯è¾¾æˆ–åœ¨éšœç¢/æœªçŸ¥åŒºï¼Œä¸å‘è½¦ã€‚')
        poses = result.result.path.poses
        length = sum(
            math.hypot(
                a.pose.position.x - b.pose.position.x,
                a.pose.position.y - b.pose.position.y,
            )
            for a, b in zip(poses, poses[1:])
        )
        if not math.isfinite(length) or (limit <= 25 and length > 1.0) or (limit > 25 and length > 15.):
            raise GoalRejected(f'è§„åˆ’è·¯å¾„è¿‡é•¿ï¼ˆ{length:.2f} mï¼‰ï¼Œå·²æ‹’ç»ã€‚')
        if not endpoints() or not pose_now():
            raise PlanningUnavailable('å®šä½æˆ–é€Ÿåº¦é“¾è·¯å¤±æ•ˆã€‚')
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
                    raise PlanningUnavailable('è‡ªåŠ¨é€‰ç‚¹æœŸé—´å¤±åŽ»å®šä½ã€‚')
                try:
                    length = plan_route(candidate, 25, deadline=deadline)
                except PlanningUnavailable:
                    raise
                except GoalRejected:
                    continue
                print(
                    f'è‡ªåŠ¨çŸ­æµ‹é¢„æ£€é€šè¿‡ï¼šè·ç¦» {distance:.2f} mï¼Œ'
                    f'æ–¹å‘ç›¸å¯¹è½¦å¤´ {offset:+d}Â°ï¼Œè·¯å¾„ {length:.2f} mã€‚',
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
                raise GoalRejected('æ·±åº¦é¿éšœæ•°æ®è¶…è¿‡ 1 ç§’æœªæ›´æ–°ï¼ŒçŸ­æµ‹æœªå‘è½¦ã€‚')
            behavior_tree = kit / 'r550_short_navigation.xml'
            if not behavior_tree.is_file():
                raise RuntimeError('0.5 m çŸ­æµ‹è¡Œä¸ºæ ‘ç¼ºå¤±ã€‚')
            goal.behavior_tree = str(behavior_tree)
            print('çŸ­æµ‹é…ç½®ï¼šå•æ¬¡è§„åˆ’ï¼ŒåŠ¨ä½œåº”ç­” 300 msï¼ŒMPPI æ¯å‘¨æœŸ 1000 æ¡å€™é€‰è½¨è¿¹ã€‚', flush=True)
            initial_odom = live['odom'][1].pose.pose.position
            target = pose.pose
            orientation = target.orientation
            target_yaw = math.atan2(
                2 * (orientation.w * orientation.z + orientation.x * orientation.y),
                1 - 2 * (orientation.y ** 2 + orientation.z ** 2),
            )
        print(f'å¯¼èˆªå¯åŠ¨ï¼Œè§„åˆ’ {length:.2f} mã€‚Ctrl+C å–æ¶ˆï¼Œç´§æ€¥æƒ…å†µç”¨å®žä½“æ€¥åœã€‚', flush=True)
        sending = nav.send_goal_async(goal)
        active = future_result(sending, 4, 'å¯¼èˆªç›®æ ‡æŽ¥æ”¶çŠ¶æ€è¶…æ—¶ã€‚')
        sending = None
        if not active or not active.accepted:
            raise RuntimeError('å¯¼èˆªç›®æ ‡æœªè¢«æŽ¥å—ã€‚')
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
            print(f'{reason} å·²è¯·æ±‚å–æ¶ˆã€‚', flush=True)
            terminal = future_result(pending, 4, 'æœªç¡®è®¤çŸ­æµ‹åŠ¨ä½œå·²ç»“æŸã€‚')
            if terminal is None or terminal.status not in (
                GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED,
            ):
                raise RuntimeError('æœªç¡®è®¤çŸ­æµ‹åŠ¨ä½œå·²ç»“æŸã€‚')
            if short_timing:
                short_timing.event('goal_ended', status=terminal.status)
            active = None
            raise GoalRejected(f'{reason} å¯¼èˆªåŠ¨ä½œå·²ç»“æŸã€‚')

        while not pending.done():
            check_children()
            rclpy.spin_once(node, timeout_sec=.12)
            now = time.monotonic()
            if pending.done():
                break
            if now > deadline:
                if short:
                    cancel_short('25 ç§’å†…æœªå®ŒæˆçŸ­æµ‹ã€‚')
                raise RuntimeError('å¯¼èˆªè¶…æ—¶ï¼Œè¯·è§‚å¯Ÿè½¦è¾†ã€‚')
            if short and not short_depth_ready():
                cancel_short('æ·±åº¦é¿éšœæ•°æ®è¶…è¿‡ 1 ç§’æœªæ›´æ–°ã€‚')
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
                        commands.append('æ— æ–°æ•°æ®')
                location = pose_now_full()
                remaining = 'ç›®æ ‡ä½å§¿æš‚ä¸å¯ç”¨'
                if location is not None:
                    distance = math.hypot(target.position.x - location[0], target.position.y - location[1])
                    yaw_error = math.degrees(math.remainder(target_yaw - location[2], math.tau))
                    remaining = f'å‰©ä½™ {distance:.2f} mï¼Œæœå‘å·® {yaw_error:+.0f}Â°'
                print(
                    f'çŸ­æµ‹è¿›åº¦ {now - started:.0f} sï¼Œé‡Œç¨‹è®¡å‡€ä½ç§» {displacement:.2f} mï¼Œ'
                    f'{remaining}ã€‚å‰åŽé€Ÿåº¦ {commands[0]} / {commands[1]}ï¼Œ'
                    f'é‡Œç¨‹è®¡é€Ÿåº¦ ({odom_twist.linear.x:+.3f}, {odom_twist.angular.z:+.3f})ï¼ˆm/s, rad/sï¼‰ã€‚',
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
                    raise RuntimeError('å®šä½ã€é›·è¾¾æˆ–é‡Œç¨‹è®¡æ•°æ®ä¸­æ–­ï¼Œå–æ¶ˆå¯¼èˆªã€‚')
            else:
                lost_since = None
        result = pending.result()
        active = None
        if short and result is not None and result.status in (
            GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED,
        ):
            raise GoalRejected(f'çŸ­æµ‹åŠ¨ä½œå·²ç»“æŸï¼ŒNav2 çŠ¶æ€ {result.status}ã€‚')
        if not result or result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f'å¯¼èˆªæœªæˆåŠŸï¼ˆçŠ¶æ€ {getattr(result,"status",None)}ï¼‰ï¼Œä¸æ’­æŠ¥ã€‚')
        print('Nav2 åˆ°è¾¾æˆåŠŸã€‚', flush=True)

    try:
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=.15)
        allowed_startup_nodes = {
            node.get_name().lstrip('/'),
            'r550_workbench_status_probe',
            'camera',
            'camera/camera',
            'r550_ssh_jpeg_source',
            # The operator's RViz now runs on the VM and joins this domain over
            # the hotspot, so its node and TF listener are expected.
            'rviz',
        }
        unexpected_nodes = {
            name
            for name in node.get_node_names()
            if name.lstrip('/') not in allowed_startup_nodes
            and not name.lstrip('/').startswith('_ros2cli_daemon_')
            and not name.lstrip('/').startswith('transform_listener_impl_')
        }
        if unexpected_nodes:
            raise RuntimeError(
                'è½¦ç«¯éš”ç¦»åŸŸä¸­å·²æœ‰å…¶ä»– ROS èŠ‚ç‚¹ï¼š'
                + ', '.join(sorted(unexpected_nodes))
            )
        launch('model','ros2','launch',str(home/'robocup_nav/scripts/r550_model.launch.py'))
        # Small point transforms run faster without a BLAS worker pool competing with Nav2.
        launch('depth_filter', 'env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1',
               'python3', str(kit/'r550_depth_obstacle_filter.py'),
               '--ros-args', '-p', 'publish_period:=0.125')
        launch('lidar','ros2','launch','turn_on_wheeltec_robot','wheeltec_lidar.launch.py')
        launch('base','ros2','launch','turn_on_wheeltec_robot','base_serial.launch.py')
        launch('ekf','ros2','launch','turn_on_wheeltec_robot','wheeltec_ekf.launch.py','carto_slam:=false')
        launch('map_server','/opt/ros/humble/lib/nav2_map_server/map_server','--ros-args','--params-file',str(params))
        launch('amcl','/opt/ros/humble/lib/nav2_amcl/amcl','--ros-args','--params-file',str(params))
        launch('localization','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=lifecycle_manager_localization','-p','autostart:=true','-p','node_names:=[map_server, amcl]')
        if os.environ.get('R550_CAR_RVIZ', '0') == '1':
            launch('rviz','rviz2','-d',str(kit/'field.rviz'))
            print('RViz æ‰“å¼€åŽï¼Œä¿æŒè½¦ä¸åŠ¨ï¼Œç”¨ 2D Pose Estimate å¯¹é½è½¦ä½ã€è½¦å¤´å’Œå¢™ä½“ã€‚å¯ä»¥åå¤è°ƒæ•´ï¼Œä¸è®¡æ—¶ã€‚', flush=True)
        else:
            print('è½¦ç«¯ RViz å·²å…³é—­ï¼ˆR550_CAR_RVIZ=0ï¼‰ï¼šè¯·åœ¨è™šæ‹Ÿæœºç”¨ r550-vm-rviz æŸ¥çœ‹åœ°å›¾ä¸Žé›·è¾¾ï¼Œè½¦ç«¯ç®—åŠ›å…¨éƒ¨ç•™ç»™å®šä½ã€é¿éšœå’Œå¯¼èˆªã€‚', flush=True)
        while True:
            answer = terminal_line(
                'å¯¹é½åŽè¾“å…¥ READYï¼›è‹¥è½¦å·²æ”¾åœ¨ P1ï¼Œå¯è¾“å…¥ POSE_P1 ä¸€é”®å®šä½ï¼ˆCtrl+C é€€å‡ºï¼‰ï¼š\n'
            )
            if answer == 'POSE_P1':
                publish_initial_pose(0.122, 1.314, 1.808)
                continue
            if answer != 'READY':
                continue
            if pose_now() is not None:
                break
            print('è¿˜æ²¡æ”¶åˆ°æœ‰æ•ˆå®šä½ã€‚æ£€æŸ¥ RViz ä¸­é›·è¾¾ç‚¹æ˜¯å¦æ˜¾ç¤ºï¼Œå†è¾“å…¥ READYã€‚', flush=True)
        for name, child in children:
            if name == 'rviz' and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGINT)
                    child.wait(timeout=3.)
                    print('RViz å·²å…³é—­ï¼Œè½¦ç«¯ç®—åŠ›ä¼˜å…ˆç”¨äºŽå®šä½ã€é¿éšœå’Œå¯¼èˆªã€‚', flush=True)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        launch('navigation','ros2','launch',str(config/'r550_navigation_guard_v2.launch.py'),'params_file:='+str(params),'use_composition:=False','use_sim_time:=False','autostart:=True')
        services = {name:node.create_client(GetState,'/'+name+'/get_state') for name in
            ('map_server','amcl','collision_monitor','planner_server','controller_server','bt_navigator','behavior_server')}
        wait(lambda: all(c.service_is_ready() for c in services.values()), 30, 'å¯¼èˆªæˆ–å®šä½æœåŠ¡æœªå¯åŠ¨ã€‚')
        until = time.monotonic() + 60
        for name,c in services.items():
            while time.monotonic() < until:
                future = c.call_async(GetState.Request())
                retry_at = min(until, time.monotonic() + 5)
                wait(
                    lambda: future.done() or time.monotonic() >= retry_at,
                    until - time.monotonic() + .15,
                    f'{name} æœªæ¿€æ´»ã€‚',
                )
                if not future.done():
                    c.remove_pending_request(future)
                    continue
                result = future.result()
                if result and result.current_state.label == 'active':
                    break
                time.sleep(.2)
            else:
                raise RuntimeError(f'{name} æœªæ¿€æ´»ã€‚')
        wait(lambda: nav.server_is_ready() and plan.server_is_ready(), 5, 'å¯¼èˆªåŠ¨ä½œæœªå°±ç»ªã€‚')
        wait(endpoints, 8, 'é€Ÿåº¦é“¾è·¯ä¸åŒ¹é…ï¼š'+str([(e.node_name,e.topic_type) for e in node.get_subscriptions_info_by_topic('/cmd_vel')]))
        picked.clear()
        print('å¯¼èˆªå·²å°±ç»ªã€‚å¯ç‚¹å‡»å·¥ä½œå°â€œè‡ªåŠ¨0.5mçŸ­æµ‹â€ï¼Œæˆ–åœ¨ RViz ç”¨ 2D Goal Pose ç‚¹é€‰å‰æ–¹ç©ºåœ°ï¼›é€‰ç‚¹ä¸è®¡æ—¶ã€‚', flush=True)
        for short in (True, False):
            if not short:
                # Discard clicks queued while the short test was in progress.
                for _ in range(12):
                    rclpy.spin_once(node,timeout_sec=.02)
                picked.clear()
                print('çŸ­æµ‹ç»“æŸã€‚å…¨ç¨‹æ¸…åœºåŽï¼Œå¯åœ¨å·¥ä½œå°ç‚¹å‡»â€œè‡ªåŠ¨é€‰æ‹©å‡ºå£ P9â€ï¼Œæˆ–è¾“å…¥ EXIT_AUTOï¼›ä¹Ÿå¯åœ¨ RViz ç‚¹é€‰ P9â‰ˆ(-4.13, 7.97)ã€‚', flush=True)
            while True:
                p = wait_short_goal() if short else wait_exit_goal()
                if not short:
                    picked.clear()
                q = pose_now()
                if not q or p.header.frame_id != 'map':
                    print('å®šä½æˆ–ç›®æ ‡åæ ‡ç³»æš‚ä¸å¯ç”¨ï¼Œæœªå‘è½¦ã€‚ç¡®è®¤é›·è¾¾ä¸Žåœ°å›¾å¯¹é½åŽï¼Œè¯·é‡æ–°ç‚¹é€‰ç›®æ ‡ã€‚', flush=True)
                    continue
                point = p.pose.position
                d = math.hypot(q.x-point.x,q.y-point.y)
                if short and not .30 <= d <= .75:
                    print(f'çŸ­æµ‹ç‚¹å®žæµ‹è·ç¦» {d:.2f} mï¼Œé¡»åœ¨ 0.30â€“0.75 m å†…ã€‚è¯·åœ¨ RViz é‡é€‰çº¦ 0.5 m çš„ç©ºåœ°ï¼›å®šä½ä¿ç•™ï¼Œæœªå‘è½¦ã€‚', flush=True)
                    continue
                if not short and math.hypot(point.x+4.134,point.y-7.966) > .7:
                    print('é€‰ç‚¹åç¦» P9 è¶…è¿‡ 0.7 mã€‚è¯·æ ¸å¯¹å‡ºå£åŽé‡é€‰ï¼›å®šä½ä¿ç•™ï¼Œæœªå‘è½¦ã€‚', flush=True)
                    continue
                try:
                    preview_length = plan_route(p, 25 if short else 180)
                except GoalRejected as exc:
                    print(f'ç›®æ ‡é¢„æ£€å¤±è´¥ï¼š{exc} å®šä½ä¿ç•™ï¼Œæœªå‘è½¦ï¼Œè¯·é‡æ–°é€‰æ‹©ã€‚', flush=True)
                    picked.clear()
                    continue
                confirm = 'GO' if short else 'EXIT'
                print(
                    f'ç›®æ ‡ ({point.x:.2f}, {point.y:.2f})ï¼Œç›´çº¿ {d:.2f} mï¼Œ'
                    f'è§„åˆ’ {preview_length:.2f} mã€‚ç¡®è®¤é€šé“æ— äººä¸”èƒ½å®žä½“æ€¥åœåŽï¼Œ'
                    f'è¾“å…¥ {confirm} å¹¶å›žè½¦ï¼›è¾“å…¥ R å¯é‡é€‰ï¼ŒCtrl+C é€€å‡ºã€‚',
                    flush=True,
                )
                while True:
                    answer = terminal_line('> ')
                    if answer in (confirm, 'R'):
                        break
                    print(f'æœªå‘è½¦ã€‚è¾“å…¥ {confirm} ç¡®è®¤ï¼ŒR é‡é€‰ï¼Œæˆ– Ctrl+C é€€å‡ºã€‚', flush=True)
                if answer == 'R':
                    picked.clear()
                    print('è¯·åœ¨ RViz é‡æ–°ç‚¹é€‰ç›®æ ‡ã€‚', flush=True)
                    continue
                # The terminal confirmation applies only to the coordinates printed above.
                # Ignore any other clicks received while waiting for confirmation.
                picked.clear()
                if short:
                    short_timing = SensorTimingLog(run_dir / 'short_sensor_timing.jsonl')
                    print(f'çŸ­æµ‹ä¼ æ„Ÿå™¨æ—¥å¿— {short_timing.path}', flush=True)
                    short_timing.event('short_started', target_x=point.x, target_y=point.y)
                try:
                    drive(p, 25 if short else 180)
                    if short_timing:
                        short_timing.event('short_succeeded')
                except GoalRejected as exc:
                    if short_timing:
                        short_timing.event('short_rejected', message=str(exc))
                    print(f'ç›®æ ‡æ‰§è¡Œæœªå®Œæˆï¼š{exc} å®šä½ä¿ç•™ï¼Œè¯·é‡æ–°é€‰æ‹©ã€‚', flush=True)
                    picked.clear()
                    if short:
                        print('å¯¼èˆªå·²å°±ç»ªã€‚ç¡®è®¤å°è½¦å·²åœç¨³ï¼Œå†é‡æ–°é€‰æ‹©çŸ­æµ‹ç‚¹ã€‚', flush=True)
                    else:
                        print('çŸ­æµ‹ç»“æŸã€‚ç¡®è®¤å°è½¦å·²åœç¨³ï¼Œå†é‡æ–°é€‰æ‹©å‡ºå£ç›®æ ‡ã€‚', flush=True)
                    continue
                except (Exception, KeyboardInterrupt) as exc:
                    if short_timing:
                        short_timing.event('short_stopped', message=str(exc) or 'å·²å–æ¶ˆ')
                    raise
                finally:
                    if short_timing and active is None and sending is None:
                        short_timing.close()
                        short_timing = None
                break
        subprocess.run(['aplay','-q','-D','plughw:CARD=Device,DEV=0',str(wav)], check=True, timeout=12)
        print('å‡ºå£åˆ°è¾¾ï¼›è½¦è½½ USB éŸ³ç®±æ’­æŠ¥å®Œæˆã€‚', flush=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        try:
            if active is None and sending is not None:
                rclpy.spin_until_future_complete(node, sending, timeout_sec=1.)
                if not sending.done():
                    raise RuntimeError('æœªæ”¶åˆ°å¯¼èˆªç›®æ ‡çš„å—ç†çŠ¶æ€')
                active = sending.result()
            if active is not None and active.accepted:
                terminal = active.get_result_async()
                active.cancel_goal_async()
                rclpy.spin_until_future_complete(node, terminal, timeout_sec=2.)
                final = terminal.result() if terminal.done() else None
                if final is None or final.status not in (
                    GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED,
                ):
                    raise RuntimeError('æœªæ”¶åˆ°å¯¼èˆªåŠ¨ä½œçš„ç»“æŸçŠ¶æ€')
                if short_timing:
                    short_timing.event('goal_ended', status=final.status)
                print('å¯¼èˆªåŠ¨ä½œå·²ç»“æŸã€‚è¯·çŽ°åœºç¡®è®¤è½¦å·²åœã€‚', flush=True)
        except Exception as exc:
            print(f'å–æ¶ˆçŠ¶æ€æœªç¡®è®¤ï¼š{exc}ï¼›è¯·ç”¨å®žä½“æ€¥åœã€‚',flush=True)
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
        print(f'æµç¨‹åœæ­¢ï¼š{exc or "å·²å–æ¶ˆ"}',file=sys.stderr,flush=True)
        sys.exit(1)
