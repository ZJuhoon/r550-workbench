# R550 Intelligent Object-Finding Workbench

A PyQt5 desktop **control and monitoring workbench** for a Wheeltec R550 mobile robot, built for
RoboCup. The operator sees the robot's status and camera view on an Ubuntu desktop, types a room
and an object to look for, and follows the arrival, recognition and stop results.

The workbench is the orchestrator and monitor — it is not a direct velocity publisher. Motion is
delegated to the existing `field_run.py` and the Nav2 safety stack, which require completed
localisation and a passed short motion test before searching is allowed.

![Workbench UI — offline layout preview](docs/04_工作台界面_离线.png)

---

## What it does

- **Connection and bring-up** — link status (USB network by default, Wi-Fi optional), start the
  vision / YOLO process, start navigation, watch map, localisation and chassis state.
- **Localisation gate and short motion test** — verifies the robot is on the matching start marker
  before "quick localisation"; after "localisation READY" the operator runs a guarded automatic
  **0.5 m** short test. Only when that passes does the workbench unlock object finding.
- **Natural-language task selection** — e.g. `去客厅寻找` = two full laps around the room for all
  object classes; `去书房找书` = search for a specific object. The parsed task type, room and
  object are shown for confirmation before execution.
- **Segment-wise room navigation** — routes through intermediate waypoints chosen from the current
  pose and the room's passages; at every stop it re-reads the pose and the costmap and plans the
  next leg. If the room centre is occupied by a dynamic obstacle it tries a reachable nearby goal;
  otherwise it logs the failing start/goal per segment.
- **Full-room scan and voice announcement** — after arrival the robot checks clearance, then spins
  in two laps. On a **new, not-yet-announced** object class the run pauses, confirms it is
  stationary and plays a voice line (room + object), then continues the remaining angle. The
  detected list is shown at the end of the two laps. A targeted-object task has its own
  observation path.
- **Room switching and cruise** — the four-room cruise (including exit) is a separate flow with
  resume support (`继续上次巡航`); re-submitting an interrupted find task replans instead of
  resuming a previous lap angle.
- **Stopping and diagnostics** — stop current task / stop everything, segmented logs, and
  troubleshooting hints for resource occupation, global-planning failures and sensor loss.

The operator guide (Chinese) is [`docs/01_工作台使用说明_核对稿.pdf`](docs/01_工作台使用说明_核对稿.pdf)
([editable .docx](docs/01_工作台使用说明_核对稿.docx)).

---

## Architecture

| Part | Where | Role |
|---|---|---|
| Desktop workbench | `workbench/.local/share/r550_workbench/r550_workbench.py` (~143 KB, PyQt5) | orchestration, monitoring, task input, UI |
| Motion / field run | `field_run.py`, `r550_nav_to_pose.py`, `r550_route_planner.py`, `r550_cruise_task.py` | Nav2 task flow, waypoint routing, cruise |
| Vision | `r550_search_nav.py`, `r550_spin_scan.py`, `r550_depth_obstacle_filter.py`, `r550_sensor_timing.py` | scan loop, depth obstacle filtering, timing |
| Voice | `voice_cache.py`, `robocup_voice/voice_edge_demo.py` | cached voice playback |
| Link / status | `r550_remote_link.py`, `r550_status_probe.py`, `jpeg_sender.py`, `jpeg_wire.py` | robot link, JPEG stream, status probe |
| Cloud bridge | `cloud_bridge.py`, `r550_sync.py`, `cloud_bridge.service.example` | status sync (token from env `ROBOCUP_BRIDGE_TOKEN`) |
| Contract & tests | `r550_workbench_contract.py`, `test_*.py` | state contract and offline tests |
| Robot assets | `workbench/maps/`, `workbench/robocup_nav/` | occupancy map (`.pgm` + `.yaml`), launch file, room waypoints |

**Scale of this snapshot:** 31 Python files, ≈ 12.8 k physical lines — including blanks, comments,
tests and helper tools; it is not an original-code metric.

---

## Other project code from the VM backup

Two more self-contained pieces were taken out of the internal VM archive, reviewed and
sanitised (see [`SANITIZATION.md`](SANITIZATION.md)):

- **`cloud/`** — the *R550 cloud dashboard*: a FastAPI server (`app.py`) that accepts only
  whitelisted browser actions (never shell, never direct `/cmd_vel`), a polling bridge
  (`cloud_bridge.py`) that writes the command file the workbench already watches, a static
  page, a nginx deployment helper and tests. Tokens/session secrets come from environment
  variables only.
- **`yolo/`** — the seven-class object detector deployment on the RDK X5 board:
  `r550_7class_detect.py` (ONNX/CPU path) and `r550_7class_bpu.py` (BPU path, 320×320 NV12,
  DFL decoding), `data.yaml`, model-export logs and `reference/` (model-conversion config and
  reference scripts carrying their original Apache-2.0 headers).

Excluded from the archive: virtualenvs, ROS build trees, vendor/upstream ROS packages, model
weights, the photo dataset, camera and audio dumps, screenshots and logs. The 2.5 GB archive
itself is not published.

## Repository layout

```
README.md
SANITIZATION.md    what was kept / removed / scrubbed from the internal VM backup
cloud/        R550 cloud dashboard (sanitised: endpoint → example.com)
yolo/         RDK X5 YOLO11s seven-class deployment scripts, data.yaml, export logs
docs/         Chinese software-copyright package (draft):
                00_先读说明.txt
                01_工作台使用说明_核对稿.pdf / .docx   operator guide
                01_主程序源码节选_核对稿.pdf          60-page source excerpt (r550_workbench.py)
                03_文件清单.csv                       file manifest
                04_工作台界面_离线.png                 UI screenshot (offline layout preview)
workbench/    files as deployed on the Ubuntu VM (paths relative to /home/wheeltec):
                .local/bin/          r550-workbench, r550-field-run, r550-field-update,
                                     r550-sim-check, p6-watch
                .local/share/r550_workbench/   main program, modules, tests
                .config/systemd/user/          r550-sync.service
                Desktop/             launcher, r550_speed_live.py, p6_planner_watch.py
                maps/ robocup_nav/ robocup_voice/ inventory/
```

## Run (as deployed)

```bash
~/.local/bin/r550-workbench                       # default: USB network link
R550_WORKBENCH_LINK=wifi ~/.local/bin/r550-workbench
```

The workbench runs on the robot's **Ubuntu 22.04** desktop with ROS 2, PyQt5, OpenCV and NumPy.
This repository is a snapshot of the deployed files only — the robot OS image, YOLO model
weights, ROS build tree, virtual environment and training data are **not** included.

## Notes and boundaries

- The documents are a **draft package for software-copyright registration (核对稿)**. Version,
  copyright holder, co-development split and completion date are not confirmed there.
- The screenshot was generated by an offline instance — it shows the *not connected* state and is
  a layout preview only, not a live run.
- No credentials are committed. Cloud sync reads `ROBOCUP_BRIDGE_TOKEN` from the environment; the
  example env file is blank.
- The **2.5 GB internal VM project backup** (`R550-VM-project.tar.zst`) is deliberately not
  uploaded: it contains the ROS build tree, virtualenv, YOLO models and training data, camera and
  voice data, logs and partially un-redacted configuration, and it exceeds GitHub's file limit.
- Map, waypoint and inventory files are the team's competition setup — review before reuse outside
  the project.

---

## Engineering notes and handover material (added 2026-12-20, sanitised)

- **`tech-pack-20261212/`** — the technical change & diagnosis pack written on 2026-12-12:
  the 445-line main document (change list and rationale, fault-diagnosis log, current parameter
  table, start-up-to-drive checklist, known issues), the changed code snapshots in `code/`
  (`field_run.py`, `r550_cruise_task.py`, `r550_workbench.py`, `voice_edge_demo.py`, RViz
  launcher/config), 18 probe / patch / simulation scripts in `scripts/`, and the last 20 car-side
  run logs in `logs/` (navigation, amcl, ekf, lidar, map, params).
- **`handover/`** — three engineering handover documents: YOLO weight rollout & camera-stack fix
  plan, navigation & vision handover, cloud sync handover. IP addresses, server address, the public
  domain, the hotspot SSID and SSH key paths are replaced by placeholders.
- **`yolo/training-report.md`** — YOLO11s seven-class training report: 283 images (170 train /
  53 val / 60 test), **mAP50 0.990, mAP50-95 0.772**; at the workbench's 320 input / 0.70
  confidence / IoU ≥ 0.50 the new model matches **53/60** targets with 0 extra boxes (old model
  50/60).
- **`patches/`** — confidence-threshold patch (0.60–0.80), four-room cruise & obstacle-avoidance
  patch (zip), fixed-point cruise optimisation patch (zip), four-room route map.

Dataset photographs, model weights and run captures are **not** committed. `r550_workbench` code
in this pack is the 2026-12-12 snapshot — newer than the curated `workbench/` copy; both are kept
for the record. `tech-pack-20261212/logs/.../r550_field_logs20.tar.gz` was dropped because the same
logs are present unpacked.

---

## Control-chain snapshot, tools and YOLO data (added 2026-12-20, second batch)

- **`control-chain/`** — the 2026-12-12 "R550 四房间巡航与底盘速度下发" source selection
  (24 files): the speed-command path from `r550_cruise_task.py` (`select_leg` / `drive`) through
  `FollowPath` → `field_run.py` → Nav2 `controller_server.cpp` → `collision_monitor_node.cpp`
  → chassis `wheeltec_robot.cpp` → STM32 serial. It includes six modified
  `navigation2-humble` sources (`spin.cpp`, `collision_monitor_node.cpp`, `polygon.cpp`,
  `controller_server.cpp`, `optimizer.cpp`, `nav2_rotation_shim_controller.cpp`) plus the
  Wheeltec chassis source used for the serial write. Read its `README.md` first.
- **`tools/`** — 14 curated scripts from the working directory: dataset build / auto-labelling
  (`build_dataset.py`, `convert_rc.py`, `autolabel_7cls.py`, `autolabel_apple.py`), probes
  (`chain_probe.py`, `cmdvel_probe.py`, `goal_recorder.py`, `motion_probe.py`,
  `scan_sectors.py`, `stop_zone_probe.py`, `direct_goal2.py`), simulation helpers
  (`make_sim_params.py`, `make_world.py`) and the source-PDF builder. Local paths are
  placeholders (`<project-root>`, `<dataset-root>`, `~`).
- **`yolo/` data and weights** — `yolo/data/r550_yolo11s_7class_dataset_and_results.zip`
  (73.5 MB: 283 images + YOLO labels + data.yaml + provenance + metrics + report),
  `yolo/weights/r550_yolo11s_7class.pt` (18.3 MB), `yolo/preview_conf070.jpg`,
  `yolo/train_detector.py`, `yolo/results.csv`, `yolo/test_metrics.json`,
  `yolo/workbench_comparison.json`, `yolo/rc_boxes_on_sheets.txt`.

These large binaries are committed for convenience, not via Git LFS. Dataset photographs are the
team's own robot-camera captures; check them for bystanders before redistribution.
