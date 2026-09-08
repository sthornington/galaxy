#!/usr/bin/env python3
"""Supervise one immutable Galaxy release (POSIX, Python standard library only).

Run with --release DIR --state-dir DIR; --status / --stop need only --state-dir.
The private control socket avoids signaling a stale/reused PID. This supervisor
survives terminal loss when launched with nohup/setsid, not container shutdown.
Server restarts create no sessions and do not automatically restore checkpoints.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import time
import uuid


def regular_inside(directory, relative):
    path = (directory / relative).resolve(strict=True)
    if not path.is_relative_to(directory) or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"release file escapes its directory or is not regular: {relative}")
    return path


def validate_release(path):
    release = path.resolve(strict=True)
    if not release.is_dir():
        raise ValueError("release must be a directory")
    binary = regular_inside(release, "sim-server")
    if not os.access(binary, os.X_OK):
        raise ValueError("release sim-server is not executable")
    static_dir = (release / "static").resolve(strict=True)
    if not static_dir.is_relative_to(release) or not static_dir.is_dir():
        raise ValueError("release static directory escapes its release or is missing")
    for asset in ("index.html", "fallback.mjs", "webgl-stream-worker.js",
                  "viewer/sim_viewer.js", "viewer/sim_viewer_bg.wasm"):
        if regular_inside(static_dir, asset).stat().st_size == 0:
            raise ValueError(f"release asset is empty: {asset}")
    metadata = []
    for name in ("BUILD_REVISION", "SOURCE_SHA256"):
        marker = regular_inside(release, name)
        if not 0 < marker.stat().st_size <= 4096:
            raise ValueError(f"invalid release marker: {name}")
        metadata.append(marker.read_text().strip())
    if not metadata[0] or len(metadata[1]) != 64 or any(c not in "0123456789abcdef" for c in metadata[1]):
        raise ValueError("invalid release revision/source fingerprint")
    return release, binary, static_dir, metadata


def atomic_write(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as file:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def control(state_dir, operation):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        connection.connect(str(state_dir / "control.sock"))
        connection.sendall(operation.encode() + b"\n")
        data = bytearray()
        while not data.endswith(b"\n"):
            chunk = connection.recv(4096)
            if not chunk or len(data) + len(chunk) > 65536:
                raise RuntimeError("invalid supervisor control response")
            data.extend(chunk)
        return json.loads(data)


def stored_status(state_dir):
    path = state_dir / "status.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("supervisor has no valid status file")
    return json.loads(path.read_text())


def manage(args):
    state_dir = args.state_dir.resolve(strict=True)
    try:
        status = control(state_dir, "stop" if args.stop else "status")
    except (OSError, RuntimeError):
        status = stored_status(state_dir)
        status["supervisor_reachable"] = False
        print(json.dumps(status, sort_keys=True))
        return 0 if args.stop and status["state"] in ("stopped", "failed") else 1
    if not args.stop:
        print(json.dumps(status, sort_keys=True))
        return 0
    deadline = time.monotonic() + status["shutdown_timeout"] + 5
    while time.monotonic() < deadline:
        status = stored_status(state_dir)
        if status["state"] in ("stopped", "failed"):
            print(json.dumps(status, sort_keys=True))
            return 0
        time.sleep(0.05)
    raise RuntimeError("supervisor stop deadline exceeded; inspect status/logs, do not trust an old PID")


def supervise(args):
    release, binary, static_dir, metadata = validate_release(args.release)
    state_dir = args.state_dir.resolve()
    if state_dir.is_relative_to(release):
        raise ValueError("mutable state directory must be outside the immutable release")
    state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    if state_dir.stat().st_uid != os.getuid() or state_dir.stat().st_mode & 0o022:
        raise ValueError("state directory must be owned by this user and not writable by others")
    lock_fd = os.open(state_dir / "supervisor.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
        os.close(lock_fd)
        raise ValueError("supervisor lock is not a regular file")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        raise RuntimeError("another supervisor owns this state directory")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    control_path = state_dir / "control.sock"
    child = None
    stopping = False
    shutdown_deadline = None
    stop_requested = False
    restart_times = deque()
    restart_at = 0.0
    environment = os.environ.copy()
    environment["SIM_STATIC_DIR"] = str(static_dir)
    environment.setdefault("SIM_SERVER_ADDR", "127.0.0.1:8080")
    environment["SIM_SNAPSHOT_ROOT"] = str(Path(environment.get("SIM_SNAPSHOT_ROOT",
        environment.get("SIM_SERVER_SNAPSHOT_ROOT", "output/snapshots"))).resolve())
    state = dict(version=1, supervisor_pid=os.getpid(), child_pid=None, state="starting",
        release=str(release), build_revision=metadata[0], source_sha256=metadata[1],
        bind_address=environment["SIM_SERVER_ADDR"], snapshot_root=environment["SIM_SNAPSHOT_ROOT"],
        restart_count=0, max_restarts=args.max_restarts, restart_window=args.restart_window,
        shutdown_timeout=args.shutdown_timeout, last_exit_code=None)

    def publish(phase):
        state.update(state=phase, child_pid=None if child is None else child.pid,
            updated_at=datetime.now(timezone.utc).isoformat())
        atomic_write(state_dir / "status.json", json.dumps(state, sort_keys=True) + "\n")
        print(f"galaxy supervisor: {phase}, child={state['child_pid']}, revision={metadata[0]}", flush=True)

    def request_stop(_number, _frame):
        nonlocal stop_requested
        stop_requested = True

    old_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        if control_path.exists() or control_path.is_symlink():
            if not stat.S_ISSOCK(control_path.lstat().st_mode):
                raise ValueError("refusing to replace a non-socket control path")
            control_path.unlink()
        listener.bind(str(control_path))
        os.chmod(control_path, 0o600)
        listener.listen(4)
        listener.settimeout(0.05)
        atomic_write(state_dir / "supervisor.pid", f"{os.getpid()}\n")
        publish("starting")
        while True:
            now = time.monotonic()
            if stop_requested and not stopping:
                stopping = True
                shutdown_deadline = now + args.shutdown_timeout
                if child is not None and child.poll() is None:
                    child.send_signal(signal.SIGINT)
                publish("stopping")
            if child is not None:
                code = child.poll()
                if code is None and stopping and now >= shutdown_deadline:
                    print("galaxy supervisor: shutdown grace expired; killing its child", flush=True)
                    child.kill()
                    code = child.wait(timeout=5)
                if code is not None:
                    state["last_exit_code"] = code
                    child = None
                    if stopping or code == 0:
                        publish("stopped")
                        return 0
                    while restart_times and restart_times[0] < now - args.restart_window:
                        restart_times.popleft()
                    if len(restart_times) >= args.max_restarts:
                        publish("failed")
                        return 1
                    restart_times.append(now)
                    state["restart_count"] += 1
                    restart_at = now + min(args.max_backoff, args.backoff * 2 ** (len(restart_times) - 1))
                    publish("backoff")
            if stopping and child is None:
                publish("stopped")
                return 0
            if child is None and now >= restart_at:
                child = subprocess.Popen([str(binary)], env=environment, stdin=subprocess.DEVNULL,
                    start_new_session=True)
                publish("running")
            try:
                connection, _ = listener.accept()
            except socket.timeout:
                continue
            with connection:
                connection.settimeout(0.2)
                try:
                    command = connection.recv(64).strip()
                    if command == b"stop":
                        stop_requested = True
                    response = dict(state, supervisor_reachable=True)
                    if command not in (b"stop", b"status"):
                        response = {"error": "unknown control operation"}
                    connection.sendall(json.dumps(response).encode() + b"\n")
                except OSError:
                    pass
    finally:
        # Also reap the owned child if an unexpected supervisor I/O error occurs.
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=args.shutdown_timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        listener.close()
        if control_path.is_socket():
            control_path.unlink()
        (state_dir / "supervisor.pid").unlink(missing_ok=True)
        os.close(lock_fd)
        for number, handler in old_handlers.items():
            signal.signal(number, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--state-dir", type=Path, required=True)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--status", action="store_true")
    controls.add_argument("--stop", action="store_true")
    parser.add_argument("--shutdown-timeout", type=float, default=30)
    parser.add_argument("--max-restarts", type=int, default=5)
    parser.add_argument("--restart-window", type=float, default=600)
    parser.add_argument("--backoff", type=float, default=2)
    parser.add_argument("--max-backoff", type=float, default=30)
    args = parser.parse_args()
    for name in ("shutdown_timeout", "restart_window", "backoff", "max_backoff"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 3600:
            parser.error(f"{name} must be finite, positive, and at most 3600 seconds")
    if not 0 <= args.max_restarts <= 100 or args.max_backoff < args.backoff:
        parser.error("invalid restart/backoff limits")
    if not (args.status or args.stop or args.release):
        parser.error("--release is required when starting the supervisor")
    try:
        return manage(args) if args.status or args.stop else supervise(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"galaxy supervisor: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
