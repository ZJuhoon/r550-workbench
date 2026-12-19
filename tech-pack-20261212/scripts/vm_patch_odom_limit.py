from pathlib import Path

TARGET = Path.home() / ".local/share/r550_workbench/r550_cruise_task.py"
text = TARGET.read_text(encoding="utf-8")

OLD_CONST = "CRUISE_SENSOR_MAX_AGE = 0.6\nMOTION_SENSOR_TOPICS = {\n"
NEW_CONST = (
    "CRUISE_SENSOR_MAX_AGE = 0.6\n"
    "# The fused odometry may lag further than the perception streams before it\n"
    "# is treated as stale; a 0.6 s odom gap aborted a whole leg on 2026-12-11.\n"
    "SENSOR_MAX_AGE_BY_TOPIC = {\"odom\": 1.0}\n"
    "\n"
    "\n"
    "def sensor_limit(key: str, base: float) -> float:\n"
    "    \"\"\"Freshness limit for one stream (per-topic overrides win).\"\"\"\n"
    "    return max(base, SENSOR_MAX_AGE_BY_TOPIC.get(key, 0.0))\n"
    "\n"
    "\n"
    "MOTION_SENSOR_TOPICS = {\n"
)

OLD_FRESH = "    def fresh_sample(self, key: str, max_age: float = SENSOR_MAX_AGE):\n        item = self.live.get(key)\n"
NEW_FRESH = (
    "    def fresh_sample(self, key: str, max_age: float = SENSOR_MAX_AGE):\n"
    "        max_age = sensor_limit(key, max_age)\n"
    "        item = self.live.get(key)\n"
)

OLD_LOOP = """        stale = {}
        for key, topic in MOTION_SENSOR_TOPICS.items():
            fault = sensor_fault(self.live.get(key), now, clock, CRUISE_SENSOR_MAX_AGE, 0.15)
            if fault:
                stale[topic] = fault
        details = dict(stage=stage, sensors=stale, limit_ms=round(CRUISE_SENSOR_MAX_AGE * 1000),
"""
NEW_LOOP = """        stale = {}
        limits = {}
        for key, topic in MOTION_SENSOR_TOPICS.items():
            limit = sensor_limit(key, CRUISE_SENSOR_MAX_AGE)
            fault = sensor_fault(self.live.get(key), now, clock, limit, 0.15)
            if fault:
                fault["limit_ms"] = round(limit * 1000)
                stale[topic] = fault
                limits[topic] = limit
        # Headline uses the strictest violated limit; the per-topic summary
        # below carries the exact age and limit of every stale stream.
        trigger_limit = min(limits.values()) if limits else CRUISE_SENSOR_MAX_AGE
        details = dict(stage=stage, sensors=stale, limit_ms=round(trigger_limit * 1000),
"""

OLD_MSG = '        message = f"{stage}触发 {CRUISE_SENSOR_MAX_AGE:.1f} 秒数据保护"\n'
NEW_MSG = '        message = f"{stage}触发 {trigger_limit:.1f} 秒数据保护"\n'

if "SENSOR_MAX_AGE_BY_TOPIC" in text:
    print("already patched")
    raise SystemExit(0)

backup = TARGET.with_suffix(".py.bak.odom1s")
backup.write_text(text, encoding="utf-8")
print("backup:", backup)

for old, new, name in (
    (OLD_CONST, NEW_CONST, "constants"),
    (OLD_FRESH, NEW_FRESH, "fresh_sample"),
    (OLD_LOOP, NEW_LOOP, "stale_loop"),
    (OLD_MSG, NEW_MSG, "message"),
):
    if old not in text:
        print("anchor missing:", name)
        raise SystemExit(1)
    text = text.replace(old, new, 1)
    print("patched:", name)

TARGET.write_text(text, encoding="utf-8")
import py_compile

py_compile.compile(str(TARGET), doraise=True)
print("compile OK")
print("odom limit:", "SENSOR_MAX_AGE_BY_TOPIC = {\"odom\": 1.0}" in text)
