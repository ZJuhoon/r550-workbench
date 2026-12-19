#!/usr/bin/env python3
"""Read-only R550 velocity display. Python 3.7+, no ROS dependencies."""
import argparse
import json
import queue
import shlex
import subprocess
import sys
import threading
import time

# This small reader runs on the robot. All timestamps are compared on that host.
READER = r"""
import csv, json, math, sys, time
from pathlib import Path

root = Path(sys.argv[1]).expanduser()
keys = ['request_mps', 'filtered_mps', 'odom_mps']
def sample(f):
    with f.open('rb') as stream:
        header = stream.readline(2048).decode('utf-8-sig').strip().split(',')
        start = stream.tell()
        end = stream.seek(0, 2)
        stream.seek(max(start, end - 8192))
        data = stream.read(8192).split(b'\n')[:-1]
    for line in reversed(data):
        cells = next(csv.reader([line.decode('ascii', errors='replace')]), [])
        if len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        try:
            stamp = float(row['unix_s'])
            if not math.isfinite(stamp):
                continue
            vals = [float(row[k]) if row[k] else None for k in keys]
            if any(v is not None and not math.isfinite(v) for v in vals):
                continue
            for i, key in enumerate(('request_age', 'filtered_age')):
                if row.get(key) and not 0 <= float(row[key]) <= .35:
                    vals[i] = None
            return [f.parent.name, time.strftime('%H:%M:%S', time.localtime(stamp)),
                    round(time.time()-stamp, 3), vals]
        except (KeyError, ValueError, OverflowError, OSError):
            continue
    return [f.parent.name, '', None, []]

current = None
check = 0
while True:
    try:
        if time.monotonic() >= check:
            files = root.glob('field_*/speed_chain.csv')
            current = max(files, key=lambda f: f.stat().st_mtime_ns, default=None)
            check = time.monotonic() + 1
        result = sample(current) if current else ['', '', None, []]
    except OSError:
        current = None
        result = ['IO_ERROR', '', None, []]
    try:
        print(json.dumps(result), flush=True)
    except BrokenPipeError:
        break
    time.sleep(.2)
"""

def display(item):
    folder, stamp, age, values = item
    if folder == 'IO_ERROR':
        return '日志读取失败，正在重试'
    if not folder:
        return '等待工作台生成 speed_chain.csv'
    if age is None:
        return folder + '  等待首条有效采样'
    if not 0 <= age <= 1.0:
        return folder + '  无实时数据，末次采样 ' + stamp + '（不能据此判断停车）'
    nums = ['   --   ' if v is None else f'{v:+8.4f}' for v in values]
    return f'{stamp}   {nums[0]}       {nums[1]}       {nums[2]}     {folder}'

def session(args):
    if args.local:
        cmd = [sys.executable, '-u', '-', args.root]
    else:
        cmd = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ConnectTimeout=5', '-o', 'ServerAliveInterval=2',
               '-o', 'ServerAliveCountMax=2', '--', args.host,
               'python3 -u - ' + shlex.quote(args.root)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    messages = queue.Queue()
    def receive():
        try:
            for raw in proc.stdout:
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, list) and len(msg) == 4:
                        messages.put(msg)
                except (ValueError, UnicodeError):
                    pass
        finally:
            messages.put(None)
    try:
        threading.Thread(target=receive, daemon=True).start()
        proc.stdin.write(READER.encode('utf-8'))
        proc.stdin.close()
        while True:
            try:
                item = messages.get(timeout=1.2)
            except queue.Empty:
                show('通信等待中，当前速度未知')
                continue
            if item is None:
                return
            show(display(item))
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def show(line):
    if sys.stdout.isatty():
        print('\r\033[2K' + line, end='', flush=True)
    else:
        print(line, flush=True)

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description='R550 实时速度监视器')
    parser.add_argument('--local', action='store_true', help='直接在车端运行')
    parser.add_argument('--host', default='r550', help='虚拟机中的 SSH 别名')
    parser.add_argument('--root', default='~/.local/state/r550/diagnostics')
    args = parser.parse_args()
    print('R550  前进速度 m/s  |  -- 数据缺失  |  Ctrl+C 退出监视')
    print('车端时间   request_mps   filtered_mps   odom_mps     日志目录')
    print('           MPPI 请求     避障后指令      里程计反馈')
    try:
        while True:
            show('正在读取日志…')
            try:
                session(args)
            except FileNotFoundError:
                print('\n找不到 SSH 或 Python 解释器。')
                return 1
            except BrokenPipeError:
                pass
            show('读取中断，速度未知，3 秒后重连')
            time.sleep(3)
    except KeyboardInterrupt:
        print('\n已退出监视，未向小车发送指令。')

if __name__ == '__main__':
    sys.exit(main())

