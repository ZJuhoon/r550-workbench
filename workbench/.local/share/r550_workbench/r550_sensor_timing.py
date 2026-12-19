"""Record the receiver's view of stamped sensor streams without blocking ROS callbacks."""

import json
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time


def stamp_nanoseconds(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def sensor_fault(sample, now_monotonic, now_ros_ns, max_age, future_slack):
    if sample is None:
        return {"reason": "no_sample"}
    received_at, message = sample
    stamp_ns = stamp_nanoseconds(message)
    receipt_age = now_monotonic - received_at
    stamp_age = (now_ros_ns - stamp_ns) / 1e9 if stamp_ns else None
    if stamp_age is None:
        reason = "invalid_stamp"
    elif stamp_age < -future_slack:
        reason = "future_stamp"
    elif receipt_age > max_age:
        reason = "no_recent_receipt"
    elif stamp_age > max_age:
        reason = "source_stamp_stale"
    else:
        return None
    return {
        "reason": reason,
        "source_stamp_unix_ns": stamp_ns or None,
        "last_receive_monotonic_ns": round(received_at * 1e9),
        "since_receive_ms": round(receipt_age * 1000, 3),
        "source_age_ms": round(stamp_age * 1000, 3) if stamp_age is not None else None,
    }


class SensorTimingLog:
    def __init__(self, path):
        self.path = path
        self._stream = path.open("a", encoding="utf-8")
        self._queue = Queue(maxsize=4096)
        self._closed = Event()
        self._previous = {}
        self._dropped = 0
        self._worker = Thread(target=self._write, name="r550-sensor-log", daemon=True)
        self._worker.start()

    def _append(self, record):
        try:
            self._queue.put_nowait(record)
        except Full:
            self._dropped += 1

    def sample(self, topic, message, received_at):
        receipt_ns = round(received_at * 1e9)
        wall_ns = time.time_ns()
        previous = self._previous.get(topic)
        self._previous[topic] = (receipt_ns, wall_ns)
        self._append({
            "event": "sensor_received",
            "topic": topic,
            "source_stamp_unix_ns": stamp_nanoseconds(message) or None,
            "received_at_unix_ns": wall_ns,
            "received_at_monotonic_ns": receipt_ns,
            "receive_gap_ns": receipt_ns - previous[0] if previous else None,
        })

    def event(self, name, **details):
        sensors = details.get("sensors")
        if sensors:
            for topic, fault in sensors.items():
                previous = self._previous.get(topic)
                fault["last_receive_unix_ns"] = previous[1] if previous else None
        self._append({"event": name, "at_unix_ns": time.time_ns(),
                      "at_monotonic_ns": time.monotonic_ns(), **details})

    def _write(self):
        try:
            with self._stream as stream:
                next_flush = time.monotonic() + 0.5
                while not self._closed.is_set() or not self._queue.empty():
                    try:
                        record = self._queue.get(timeout=0.2)
                    except Empty:
                        pass
                    else:
                        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if time.monotonic() >= next_flush:
                        stream.flush()
                        next_flush = time.monotonic() + 0.5
                if self._dropped:
                    stream.write(json.dumps({"event": "log_records_dropped", "count": self._dropped}) + "\n")
        except OSError as exc:
            print(f"传感器日志写入失败 {self.path} {exc}", file=sys.stderr, flush=True)

    def close(self):
        self._closed.set()
        self._worker.join(timeout=3)
