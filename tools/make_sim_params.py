#!/usr/bin/env python3
"""Build a nav2 params file for the VM simulation from nav2_bringup defaults."""
import copy
import os
import subprocess

import yaml

prefix = subprocess.check_output(
    ["bash", "-lc", "source /opt/ros/humble/setup.bash && ros2 pkg prefix nav2_bringup"]
).decode().strip()
default = os.path.join(prefix, "share/nav2_bringup/params/nav2_params.yaml")

with open(default, encoding="utf-8") as fh:
    p = yaml.safe_load(fh)

home = os.path.expanduser("~")
map_yaml = os.path.join(home, "maps/r550_room_20261117_205100_table_closed_solid.yaml")
out = os.path.join(home, "r550_sim/nav2_sim_params.yaml")

p["map_server"]["ros__parameters"]["yaml_filename"] = map_yaml
p["map_server"]["ros__parameters"]["use_sim_time"] = True

amcl = p["amcl"]["ros__parameters"]
amcl.update(
    use_sim_time=True,
    set_initial_pose=True,
    initial_pose={"x": 0.122, "y": 1.314, "z": 0.0, "yaw": 1.808},
    laser_max_range=12.0,
    laser_min_range=0.15,
    laser_model_type="likelihood_field",
)

cs = p["controller_server"]["ros__parameters"]
cs["use_sim_time"] = True
cs["controller_frequency"] = 10.0
follow = cs["FollowPath"]
follow["vx_max"] = 0.50
follow["vx_min"] = 0.0
follow["wz_max"] = 0.38
follow["batch_size"] = 600
follow["time_steps"] = 26
follow["model_dt"] = 0.1
cruise = copy.deepcopy(follow)
cruise["vx_min"] = 0.30
cs["CruisePath"] = cruise
cs["controller_plugins"] = ["FollowPath", "CruisePath"]

for section in ("planner_server", "bt_navigator", "behavior_server"):
    if section in p:
        p[section]["ros__parameters"]["use_sim_time"] = True

local = p["local_costmap"]["local_costmap"]["ros__parameters"]
local["use_sim_time"] = True
local["rolling_window"] = True
local["width"] = 3
local["height"] = 3
local["resolution"] = 0.05
local["update_frequency"] = 5.0
local["publish_frequency"] = 2.0

glob = p["global_costmap"]["global_costmap"]["ros__parameters"]
glob["use_sim_time"] = True
glob["resolution"] = 0.05

with open(out, "w", encoding="utf-8") as fh:
    yaml.safe_dump(p, fh, allow_unicode=True)
print("written", out, os.path.getsize(out), "bytes")
print("sections:", ", ".join(sorted(p.keys())))
