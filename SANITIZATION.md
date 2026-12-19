# Sanitisation record — what from the VM backup was kept, removed or altered

Date: 2026-12-19 · Source: `R550-VM-project.tar.zst` (2.34 GB compressed, ≈ 6.4 GB
uncompressed, 81 924 entries, 21 top-level directories)

SHA-256 of the archive (checked against `SHA256.txt`):

```
3eb59883687f0d07af399dc2d959c0fdf424809ab254edf24b54846ce93abe5f  R550-VM-project.tar.zst  ✓ matches
```

**Rule applied:** keep only the project's own, human-readable source and configuration. Leave
out environments, compiled binaries, model weights, raw sensor data, logs, screenshots and
third-party packages. Scrub endpoints, machine paths and anything token-like from what is kept.

The internal archive itself is **not** in this repository.

---

## Kept — added in this update

| Folder | Files | What it is |
|---|---:|---|
| `cloud/` | 8 | R550 cloud dashboard: FastAPI app (`app.py`), bridge (`cloud_bridge.py`), static page, nginx deploy script, tests, README |
| `yolo/` | 11 | Seven-class YOLO deployment on the RDK X5: `r550_7class_detect.py` (ONNX/CPU path) and `r550_7class_bpu.py` (BPU path, 320×320, NV12), `data.yaml`, export logs, `reference/` (model-conversion config + reference scripts) |

`cloud/` is the team's own server code — browser commands are whitelisted, the bridge polls the
server and writes the already-watched command file; the workbench still enforces its own
localisation / short-test gate.

`yolo/reference/` and the export helper keep their original Apache-2.0 headers — they are the
RDK X5 deployment reference, included for context only.

## Removed — not uploaded

| Category | Examples in the archive | Size | Why left out |
|---|---|---:|---|
| Python virtualenvs | `robocup_yolo/.venv`, `r550-yolo-7class/rdkx5-deploy/mapper-env`, `export-site` | ≈ 2.0 GB | machine-specific binaries |
| ROS build / install / log | `wheeltec_ros2/build`, `install`, `log` | ≈ 3 GB | build artifacts |
| Third-party ROS packages | Wheeltec vendor packages, `navigation2-humble`, `wheeltec_robot_urdf` meshes | ≈ 1.2 GB | third-party distribution, not ours to republish |
| Model weights | `*.pt`, `*.onnx`, `*.bin` | 18–37 MB each | binaries; not needed to read the code |
| Datasets / samples | `r550-yolo-7cls/images/{train,val,test}` (241 photos), `sample-set`, `holdout.zip` | ≈ 100 MB | venue photographs, not committed |
| Camera dumps | `camera/` | 62 MB | raw sensor data |
| Audio / voice cache | `.local/share/r550_workbench/audio`, `.roomvoice.*` | ≈ 90 MB | TTS clips and caches |
| Screenshots, stage snapshots | `R550-20261210/R550/stage_dec09` screen grabs, `vm_*.png` | 48 MB | contain desktop / venue imagery |
| Logs | `.ros/log`, gazebo logs, training logs | ≈ 11 MB + | run-time noise |
| Backups, patches, duplicate versions | `r550-before-*`, `*-staged-*.py`, `*.bak*` | — | superseded copies |

Altogether **309 candidate files (1.85 MB) were extracted for review**; 19 were kept and added
to this repository (the other extracted files were vendor/third-party ROS packages). Everything
else stayed in the archive.

## Scrub applied to the kept text

| Before | After | Where |
|---|---|---|
| `https://sievox.cn` (team's public endpoint) | `https://example.com` | `cloud/app.py`, `cloud/cloud_bridge.py`, `cloud/README.md`, `cloud/static/index.html`, `cloud/cloud_bridge.service.example` |
| `/home/wheeltec` | `~` | `yolo/export.log`, `yolo/export-cpu.log` |

No literal credentials were present in the kept files: tokens, session secret and the admin
password hash are read from environment variables (`ROBOCUP_BRIDGE_TOKEN`,
`ROBOCUP_SESSION_SECRET`, `ROBOCUP_ADMIN_PASSWORD_HASH`); the `.example` files contain empty
placeholders. A regex sweep of the extracted text (API-key shapes, `token=`/`password=` literals,
IPs, e-mails, private-key headers) found no hard-coded secret to remove. `127.0.0.1` in the nginx
config is localhost and stays.

## Not checked / known issues

- Nothing was executed here (no Ubuntu / ROS / RDK X5 runtime) — the kept scripts are a reading
  snapshot, not a tested build.
- **Class order differs**: the deploy scripts list
  `book, orange, banana, apple, keyboard, scissors, mouse`, while the dataset `data.yaml`
  lists `book, orange, banana, apple, cup, keyboard, scissors`. Check which label set the
  exported weights were trained with before reusing the scripts.
- The internal archive contains a `.local` copy of the workbench with newer/older revisions and
  local backups. This repository keeps the curated snapshot in `workbench/` plus the 2026-12-18
  additions above; it does not try to merge every revision.
- The 2.5 GB archive still contains whatever was not removed at collection time — treat it as
  internal, not as a publishable artefact.

---

## 2026-12-20 additions — engineering notes, handover documents, YOLO report, patches

Sources: `default-workspace/r550/tech-pack-20261212/` and the R550 outputs folder in
`Documents/Codex/2026-12-10/zhe/outputs/`. Files added under `tech-pack-20261212/`,
`handover/`, `yolo/training-report.md` and `patches/`.

| Region | What was changed |
|---|---|
| `tech-pack-20261212/**` (145 of 239 text files) | `/home/wheeltec` → `~` in logs, params, scripts and docs |
| `tech-pack-20261212/logs/car/r550_field_logs20.tar.gz` | dropped — duplicate of the unpacked logs; it was a binary archive that could not be pattern-scanned |
| `handover/R550-七类权重上线与相机栈修复方案.md` | hotspot/LAN IPv4 addresses → `<ip>`; hotspot SSID → `<hotspot-ssid>`; hotspot profile → `<hotspot-profile>`; SSH key paths → `<ssh-private-key>` / `<known-hosts-file>` |
| `handover/R550-导航与视觉交接文档.md` | LAN IPv4 addresses → `<ip>` / `<ip>:22`; Windows project path → `<project-root>`; `/home/wheeltec` → `~` |
| `handover/R550-云端同步交接.md` | public domain → `example.com`; server IPv4 → `<server-ip>` |

Kept but noted: the two voice scripts reference a local key **file name**
(`~/.ssh/id_r550_ed25519`); no key material is present anywhere in the repository. Account names
like `wheeltec` are the vendor's default robot user, not a person. The `docs/` soft-copyright
package and `workbench/` were not modified by this round.

Not added: dataset photographs (venue images), model weights (`.pt`/`.onnx`), run captures,
`R550-control` / `R550-control-080` snapshots (superseded by `tech-pack` code), and the
`R550-*.tar.gz` full-search archives.

---

## 2026-12-20 second batch — control-chain, tools, YOLO data and weights

Added: `control-chain/` (24 files from `R550-control.zip`), `tools/` (14 curated scripts from
`default-workspace/r550/`), and the YOLO dataset zip / weights / preview / metrics under `yolo/`.

| Region | Change |
|---|---|
| `tools/*.py` | Windows project, dataset and Codex output paths → `<project-root>`, `<dataset-root>`, `<handoff-root>`, `<codex-outputs>`; `/home/wheeltec` → `~` |
| `control-chain/r550_install_collision_guard_v2.py` | `/home/wheeltec` → `~` |
| `yolo/train_detector.py`, metrics, preview, dataset zip, `.pt` weights | copied as-is (text scan of the scripts found no credentials; weights and images carry no text) |

**Excluded on purpose** — several analysis scripts in the working directory contain a
**plaintext server IP / username / password** (for example `cloud_direct_check.py`,
`cloud_status_report.py`, `server_health.py`, `server_facts.py`, `nginx_facts.py`,
`dsh_ssh.py`, `deploy_bridge.py`, `draw_arch*.py`, `q_cmds.py`, `q_bridge_now.py`,
`train_yolo.py`, `vm_voice_test.py`). None of them were copied into the repository. If those
files were ever shared elsewhere, the server password should be rotated. `cloud_check2.py` /
`cloud_probe*.py` were also skipped (hard-coded server URL).

Skipped as superseded / low value: the earlier three-class weights
(`R550-YOLO11s-书橙子香蕉.pt`), `R550-YOLO11s-标注与测试结果.zip`, old control snapshots
(`R550-control-080.zip`, `R550-arrival-zones.zip`), the RDK X5 ONNX/BPU binaries inside the
VM archive, and `datasets/rc_raw` (534 MB raw captures).
