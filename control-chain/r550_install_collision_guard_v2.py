#!/usr/bin/env python3
"""Install (but do NOT launch) a separate guarded Nav2 configuration for R550.

Run this script on the R550 over SSH stdin. It never edits vendor files,
stops ROS processes, or publishes motor commands.
"""

from pathlib import Path
import ast
import yaml


ROBOT_HOME = Path('~')
WORKSPACE = ROBOT_HOME / 'wheeltec_ros2'
LAUNCH_SRC = WORKSPACE / 'install/nav2_bringup/share/nav2_bringup/launch/navigation_launch.py'
PARAM_SRC = WORKSPACE / 'src/wheeltec_robot_nav2/param/wheeltec_params/param_mini_mec_nav_no_motion_recovery.yaml'
OUT = ROBOT_HOME / '.config/r550'
LAUNCH_DST = OUT / 'r550_navigation_guard_v2.launch.py'
PARAM_DST = OUT / 'r550_navigation_guard_050_v2.yaml'


def replace_exactly_once(body, old, new, label):
    matches = body.count(old)
    if matches != 1:
        raise RuntimeError(f'{label}: expected one occurrence, found {matches}; no files created')
    return body.replace(old, new, 1)


for source in [LAUNCH_SRC, PARAM_SRC]:
    if not source.is_file():
        raise SystemExit(f'源文件不存在，未执行安装：{source}')

launch = LAUNCH_SRC.read_text(encoding='utf-8')
launch = replace_exactly_once(
    launch,
    "    lifecycle_nodes = ['controller_server',",
    "    lifecycle_nodes = ['collision_monitor',\n                       'controller_server',",
    '生命周期管理列表',
)
launch = replace_exactly_once(
    launch,
    "    remappings = [('/tf', 'tf'),\n                  ('/tf_static', 'tf_static')]",
    "    remappings = [('/tf', 'tf'),\n                  ('/tf_static', 'tf_static'),\n                  ('/cmd_vel', '/cmd_vel_nav')]",
    'Nav2 速度话题重映射',
)
launch = replace_exactly_once(
    launch,
    "        actions=[\n            Node(\n                package='nav2_controller',",
    """        actions=[
            # Output /cmd_vel is intentionally NOT remapped here.
            Node(
                package='nav2_collision_monitor',
                executable='collision_monitor',
                name='collision_monitor',
                output='screen',
                respawn=use_respawn,
                respawn_delay=2.0,
                parameters=[configured_params],
                arguments=['--ros-args', '--log-level', log_level]),
            Node(
                package='nav2_controller',""",
    '防撞节点插入位置',
)
# The guarded launch must be invoked with use_composition:=false.
# With composition true, the missing collision_monitor will prevent
# lifecycle activation instead of allowing unprotected navigation.
ast.parse(launch)

cfg = yaml.safe_load(PARAM_SRC.read_text(encoding='utf-8'))
if not isinstance(cfg, dict) or 'collision_monitor' in cfg:
    raise SystemExit('源 YAML 不符合预期，未执行安装')
params = cfg['controller_server']['ros__parameters']
follow = params['FollowPath']
if follow.get('primary_controller') != 'nav2_mppi_controller::MPPIController':
    raise SystemExit('MPPI 控制器结构与已验证配置不同，未执行安装')

# Keep all earlier safety settings; change only forward speed and AMCL thresholds.
follow['vx_max'] = 0.50
cfg['amcl']['ros__parameters']['update_min_d'] = 0.05
cfg['amcl']['ros__parameters']['update_min_a'] = 0.05

# Humble's collision monitor uses max_points, NOT min_points.
# 1 means more than one laser return inside the zone is needed to trigger.
cfg['collision_monitor'] = {
    'ros__parameters': {
        'use_sim_time': False,
        'base_frame_id': 'base_footprint',
        'odom_frame_id': 'odom_combined',
        'cmd_vel_in_topic': '/cmd_vel_nav',
        'cmd_vel_out_topic': '/cmd_vel',
        'transform_tolerance': 0.2,
        'source_timeout': 1.0,
        'stop_pub_timeout': 2.0,
        'polygons': ['StopZone', 'SlowZone'],
        'StopZone': {
            'type': 'polygon',
            'points': '[[0.80, 0.22], [0.80, -0.22], [-0.28, -0.22], [-0.28, 0.22]]',
            'action_type': 'stop',
            'max_points': 1,
            'visualize': True,
            'polygon_pub_topic': '/r550_stop_zone',
        },
        'SlowZone': {
            'type': 'polygon',
            'points': '[[1.30, 0.27], [1.30, -0.27], [-0.35, -0.27], [-0.35, 0.27]]',
            'action_type': 'slowdown',
            'slowdown_ratio': 0.45,
            'max_points': 1,
            'visualize': True,
            'polygon_pub_topic': '/r550_slow_zone',
        },
        'observation_sources': ['scan'],
        'scan': {'type': 'scan', 'topic': '/scan'},
    }
}

new_yaml = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
check = yaml.safe_load(new_yaml)
assert check['collision_monitor']['ros__parameters']['StopZone']['max_points'] == 1
assert check['collision_monitor']['ros__parameters']['cmd_vel_out_topic'] == '/cmd_vel'
assert check['controller_server']['ros__parameters']['FollowPath']['vx_max'] == 0.50
assert "('/cmd_vel', '/cmd_vel_nav')" in launch

# Do not overwrite existing user files; re-running an identical installer is OK.
targets = [(LAUNCH_DST, launch), (PARAM_DST, new_yaml)]
for path, content in targets:
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise SystemExit(f'目标文件已有不同内容，未覆盖：{path}')

OUT.mkdir(parents=True, exist_ok=True)
for path, content in targets:
    if not path.exists():
        path.write_text(content, encoding='utf-8')

print('R550 防撞导航 v2 配置生成成功（尚未启动）')
print('ROS 2 Humble max_points: 已修正')
print('Nav2 输出 /cmd_vel_nav，碰撞监控输出 /cmd_vel')
print('前进速度上限 0.50 m/s；首次防撞测试必须先降速')
print('AMCL 更新阈值：0.05 m / 0.05 rad')
print('原厂文件、旧安全配置及正在运行的程序：均未修改')
print('新启动文件：', LAUNCH_DST)
print('新参数文件：', PARAM_DST)
