#!/usr/bin/env python3
"""
OpenSCARA - Robotic Arm Digital Twin (single file)
==================================================
Copyright (c) 2026 Hitesh Venkatesh. MIT License (see LICENSE).
SPDX-License-Identifier: MIT
Source code : https://github.com/hiteshvhitu/OpenSCARA
Developer   : https://www.linkedin.com/in/hitesh-venkatesh/
WARNING: this software moves real hardware and comes with NO WARRANTY.

Install:
    pip install PySide6 pyvista pyvistaqt numpy

Run:
    python robot_arm_twin_v5.py                      # GUI + HTTP API on 127.0.0.1:8765
    python robot_arm_twin_v5.py --selftest           # check parser / maths without the GUI
    python robot_arm_twin_v5.py --send "x 1 100 4"   # act as a client to a running twin

Commands (same as the ESP32 console):
    init | q
    x|y|z  direction(1 or -1)  steps  delay_ms
    w angle        wrist servo
    c angle        claw servo

HTTP API (for your other software):
    GET  /cmd?c=x+1+100+4            add &wait=1 to block until the move finishes
    POST /cmd      body: plain text (one command per line)
                   or JSON {"cmd": "w 90"} / {"commands": ["x 1 100 4", "w 90"]}
    GET  /state    angles, signed steps, end effector, status (ACTIVE/BUSY/DEACTIVE), job
    POST /script   {"job_id": "...", "script": "x 1 100 4\\n..."} simulate, approve, execute
    POST /stop     stop motion and clear the queue (GET also works)

Client example (standard library only):
    from urllib.request import urlopen, Request
    urlopen(Request("http://127.0.0.1:8765/cmd", data=b"x 1 100 4\\nw 45"))

Kinematics:
    T_shoulder = Tz(z) . R(theta_s)
    T_elbow    = T_shoulder . Tx(L1) . R(theta_rel)
    T_wrist    = T_elbow . Tx(L2) . Rz(w - neutral)        (claw points down -Z)
    theta_rel  = theta_elbow_motor - r . theta_s
  r is the belt ratio (Calibration tab). r = 1: turning only the shoulder leaves the
  forearm pointing the same way. r = 0: no coupling.

Manual override (toolbar button, OFF at start) also sends commands typed in the GUI
to the ESP32, using the same URLs as manual_control.py.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CONFIG_PATH = Path(__file__).resolve().with_name("arm_twin_config.json")
DEFAULT_PORT = 8765

# Calibration defaults are PLACEHOLDERS. Calibrate against the real arm.
DEFAULT_CALIBRATION = {
    "x+": 10.0, "x-": 10.0,      # shoulder, steps per degree
    "y+": 10.0, "y-": 10.0,      # elbow, steps per degree
    "z+": 200.0, "z-": 200.0,    # lead screw, steps per cm
}

# Cumulative signed motor-step positions relative to the software reference (0).
# None means that particular bound is not configured and is not enforced.
DEFAULT_STEP_LIMITS = {
    "x": {"min": None, "max": None},
    "y": {"min": None, "max": None},
    "z": {"min": None, "max": None},
}

DEFAULT_SETTINGS = {
    "upper_arm_length": 9.6,     # cm
    "forearm_length": 10.3,      # cm
    "grip_length": 3.4,          # cm, wrist pivot down to the finger tips
    "plane": "horizontal",       # "horizontal" (SCARA) or "vertical"
    "z_target": "arm",           # "arm" or "wrist": what the lead screw carries
    "belt_ratio": 1.0,           # elbow counter-rotation per degree of shoulder
    "invert_x": False, "invert_y": False, "invert_z": False,
    "wrist_neutral": 90.0,       # servo angle at which the wrist is straight
    "claw_closed": 60.0,         # servo angle = fingers closed
    "claw_open": 0.0,            # servo angle = fingers fully open
    "invert_wrist": True,        # True: a higher servo angle turns the real claw clockwise
    "delay_factor": 1.0,         # step time = delay_ms * delay_factor
    "playback_speed": 1.0,       # 1.0 = real time
    "servo_speed": 180.0,        # degrees per second
    "simultaneous": False,       # let different axes move at the same time
    "esp32_host": "http://192.168.4.1",
    "esp32_forward_api": False,  # also forward commands that arrive over the HTTP API
    # Detection-engine jobs
    "job_dry_run": True,         # True: approved jobs are NOT sent to the ESP32
    "approval_timeout": 5.0,     # s after simulation before auto-approval
    "job_settle": 0.5,           # s pause between hardware commands
    # Joint limits for jobs (SET THESE TO YOUR ARM). y = elbow relative to upper arm.
    "x_min": -180.0, "x_max": 180.0, "y_min": -160.0, "y_max": 160.0,
    "z_min": -10.0, "z_max": 10.0,
}


class Config:
    """Settings + calibration, persisted to JSON. A bad file never crashes the app."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = path
        self.settings = dict(DEFAULT_SETTINGS)
        self.calibration = dict(DEFAULT_CALIBRATION)
        self.samples = {key: [] for key in (*DEFAULT_CALIBRATION, "belt")}
        self.step_limits = {axis: dict(bounds) for axis, bounds in DEFAULT_STEP_LIMITS.items()}
        self.warning = ""

    def load(self) -> "Config":
        if not self.path.exists():
            return self
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            saved = data.get("settings", {})
            for key, value in saved.items():
                # configs saved before "invert_wrist" existed hold the old claw defaults
                if key in ("claw_open", "claw_closed") and "invert_wrist" not in saved:
                    continue
                default = DEFAULT_SETTINGS.get(key)
                if default is None:
                    continue
                if isinstance(default, bool):
                    valid = isinstance(value, bool)
                elif isinstance(default, float):
                    valid = isinstance(value, (int, float)) and math.isfinite(value)
                else:
                    valid = isinstance(value, str)
                if valid:
                    self.settings[key] = value
            for key, value in data.get("calibration", {}).items():
                if key in self.calibration and math.isfinite(value) and value > 0:
                    self.calibration[key] = float(value)
            for key, rows in data.get("samples", {}).items():
                if key in self.samples:
                    self.samples[key] = [(float(s), float(m)) for s, m in rows
                                         if float(s) > 0 and float(m) > 0]
            for axis, limits in data.get("step_limits", {}).items():
                if axis not in self.step_limits or not isinstance(limits, dict):
                    continue
                for bound in ("min", "max"):
                    value = limits.get(bound)
                    if value is None:
                        self.step_limits[axis][bound] = None
                    elif isinstance(value, int) and not isinstance(value, bool):
                        self.step_limits[axis][bound] = value
            for axis, limits in self.step_limits.items():
                low, high = limits["min"], limits["max"]
                if low is not None and high is not None and low >= high:
                    self.step_limits[axis] = dict(DEFAULT_STEP_LIMITS[axis])
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            backup = self.path.with_suffix(".json.bad")
            try:
                self.path.replace(backup)
            except OSError:
                pass
            self.__init__(self.path)
            self.warning = f"Config unreadable ({exc}). Defaults loaded; old file -> {backup.name}"
        return self

    def save(self) -> None:
        payload = {"settings": self.settings, "calibration": self.calibration,
                   "samples": self.samples, "step_limits": self.step_limits}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # atomic: never leaves a half-written file


def fit_ratio(samples) -> float:
    """Least-squares line through the origin: steps = ratio * measured."""
    den = sum(m * m for _, m in samples)
    if den <= 0:
        raise ValueError("need at least one non-zero measurement")
    return sum(s * m for s, m in samples) / den


# =============================================================================
# 2. COMMAND PARSER (pure: no GUI, safe to call from any thread)
# =============================================================================
class CommandError(ValueError):
    pass


_ids = count(1)


@dataclass
class Command:
    name: str
    args: tuple = ()
    text: str = ""
    source: str = "ui"
    id: int = field(default_factory=lambda: next(_ids))
    done: threading.Event = field(default_factory=threading.Event)
    status: str = "queued"

    def finish(self, status: str) -> None:
        self.status = status
        self.done.set()


def _number(token: str, what: str) -> float:
    try:
        value = float(token)
    except (ValueError, OverflowError):
        raise CommandError(f"{what} must be a number, got '{token}'") from None
    if not math.isfinite(value):
        raise CommandError(f"{what} must be finite")
    return value


def parse_command(line: str, source: str = "ui") -> Command:
    parts = line.strip().lower().split()
    if not parts:
        raise CommandError("empty command")
    name, args = parts[0], parts[1:]
    text = " ".join(parts)
    if name in ("init", "q"):
        if args:
            raise CommandError(f"'{name}' takes no arguments")
        return Command(name, (), text, source)
    if name in ("x", "y", "z"):
        if len(args) != 3:
            raise CommandError(f"usage: {name} direction steps delay")
        direction = _number(args[0], "direction")
        steps = _number(args[1], "steps")
        delay = _number(args[2], "delay")
        if direction not in (1, -1):
            raise CommandError("direction must be 1 or -1")
        if steps < 0 or steps != int(steps):
            raise CommandError("steps must be a whole number >= 0 (use direction for sign)")
        if delay < 0:
            raise CommandError("delay must be >= 0")
        return Command(name, (int(direction), int(steps), delay), text, source)
    if name in ("w", "c"):
        if len(args) != 1:
            raise CommandError(f"usage: {name} angle")
        return Command(name, (_number(args[0], "angle"),), text, source)
    raise CommandError(f"unknown command '{name}'")


def parse_block(text: str, source: str) -> list:
    """Parse several lines (newline or ';'). All-or-nothing: one bad line rejects all."""
    lines = [ln.strip() for ln in text.replace(";", "\n").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise CommandError("no commands")
    commands = []
    for number, line in enumerate(lines, 1):
        try:
            commands.append(parse_command(line, source))
        except CommandError as exc:
            raise CommandError(f"line {number} '{line}': {exc}") from None
    return commands


# =============================================================================
# 3. STATE, KINEMATICS, MOTION ENGINE (pure NumPy)
# =============================================================================
@dataclass
class ArmState:
    shoulder: float = 0.0   # deg
    elbow: float = 0.0      # elbow MOTOR angle, deg
    z: float = 0.0          # cm
    wrist: float = 90.0     # servo deg
    claw: float = 45.0      # servo deg


def translate(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def rotate(axis: str, degrees: float) -> np.ndarray:
    a = math.radians(math.fmod(degrees, 360.0))
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def joint_rotation(plane: str, degrees: float) -> np.ndarray:
    # horizontal: about +Z (CCW seen from above). vertical: about -Y (positive = up).
    return rotate("z", degrees) if plane == "horizontal" else rotate("y", -degrees)


def relative_elbow(state: ArmState, belt_ratio: float) -> float:
    """Elbow angle relative to the upper arm.

    The elbow motor is stationary, so turning the shoulder alone makes the belt
    counter-rotate the forearm by belt_ratio degrees per shoulder degree.
    """
    return state.elbow - belt_ratio * state.shoulder


def forward_kinematics(state: ArmState, settings: dict) -> dict:
    """Return 4x4 world transforms for every moving frame. Origin = shoulder at z=0."""
    plane = settings["plane"]
    arm_z = state.z if settings["z_target"] == "arm" else 0.0
    wrist_z = state.z if settings["z_target"] == "wrist" else 0.0
    offset = state.wrist - settings["wrist_neutral"]
    if settings["invert_wrist"]:
        offset = -offset

    carriage = translate(z=arm_z)
    shoulder = carriage @ joint_rotation(plane, state.shoulder)
    elbow = shoulder @ translate(settings["upper_arm_length"]) @ joint_rotation(
        plane, relative_elbow(state, settings["belt_ratio"]))
    forearm_end = elbow @ translate(settings["forearm_length"])
    # The wrist turns about its local Z axis and the claw points down along -Z.
    wrist = translate(z=wrist_z) @ forearm_end @ rotate("z", offset)
    tip = wrist @ translate(z=-settings["grip_length"])
    return {"carriage": carriage, "shoulder": shoulder, "elbow": elbow,
            "forearm_end": forearm_end, "wrist": wrist, "tip": tip}


def claw_gap(state: ArmState, settings: dict) -> float:
    """Finger separation in cm. Clamped for DRAWING only; the stored angle is not."""
    span = settings["claw_open"] - settings["claw_closed"]
    ratio = 0.5 if span == 0 else (state.claw - settings["claw_closed"]) / span
    return 0.3 + 1.7 * min(1.0, max(0.0, ratio))


AXIS_FIELD = {"x": "shoulder", "y": "elbow", "z": "z", "w": "wrist", "c": "claw"}


def axis_delta(command: Command, calibration: dict, settings: dict) -> float:
    """Movement in degrees / cm produced by one x, y or z command."""
    direction, steps, _ = command.args
    ratio = calibration[command.name + ("+" if direction > 0 else "-")]
    return (-direction if settings[f"invert_{command.name}"] else direction) * steps / ratio


def check_script(commands, state: ArmState, calibration: dict, settings: dict,
                 step_positions=None, step_limits=None) -> ArmState:
    """Dry-run a script against joint and optional cumulative motor-step limits."""
    final = replace(state)
    tracked = dict(step_positions or {"x": 0.0, "y": 0.0, "z": 0.0})

    def excess():
        values = {"x": final.shoulder, "y": relative_elbow(final, settings["belt_ratio"]),
                  "z": final.z}
        return {a: max(settings[f"{a}_min"] - v, v - settings[f"{a}_max"], 0.0)
                for a, v in values.items()}

    for command in commands:
        if command.name not in AXIS_FIELD:
            raise CommandError(f"'{command.text}' is not allowed in a job")
        before, attr = excess(), AXIS_FIELD[command.name]
        if command.name in ("x", "y", "z"):
            direction, count_, _delay = command.args
            effective_sign = -direction if settings[f"invert_{command.name}"] else direction
            proposed = tracked[command.name] + effective_sign * count_
            if step_limits:
                bounds = step_limits.get(command.name, {})
                low, high = bounds.get("min"), bounds.get("max")
                if low is not None and proposed < low - 1e-9:
                    raise CommandError(f"{command.name.upper()} minimum step limit exceeded")
                if high is not None and proposed > high + 1e-9:
                    raise CommandError(f"{command.name.upper()} maximum step limit exceeded")
            tracked[command.name] = proposed
            setattr(final, attr, getattr(final, attr) + axis_delta(command, calibration, settings))
        elif 0 <= command.args[0] <= 180:
            setattr(final, attr, command.args[0])
        else:
            raise CommandError(f"'{command.text}': servo angle must be 0..180")
        for axis, amount in excess().items():
            if amount > before[axis] + 1e-6:
                raise CommandError(f"'{command.text}' exceeds the {axis.upper()} joint limit")
    return final


@dataclass
class Move:
    command: Command
    attr: str
    delta: float
    duration: float
    start: float
    progress: float = 0.0
    step_delta: float = 0.0


class MotionEngine:
    """FIFO queue + time-based interpolation and signed cumulative step tracking."""

    MAX_QUEUE = 1000

    def __init__(self, config: Config, on_start=None, on_done=None):
        self.config = config
        self.state = ArmState()
        self.steps = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.referenced = False
        self.pending: deque = deque()
        self.active: list = []
        self.force_sequential = False
        self.on_start = on_start or (lambda cmd: None)
        self.on_done = on_done or (lambda cmd: None)

    @property
    def step_positions(self):
        # V4-compatible name; values are signed effective steps after inversion.
        return self.steps

    @step_positions.setter
    def step_positions(self, value):
        self.steps = dict(value)

    @property
    def busy(self) -> bool:
        return bool(self.pending or self.active)

    def submit(self, command: Command) -> bool:
        if len(self.pending) >= self.MAX_QUEUE:
            command.finish("rejected: queue full")
            return False
        self.pending.append(command)
        return True

    def stop(self) -> int:
        """Freeze Twin state and drop queued commands; caller invalidates reference if needed."""
        dropped = [m.command for m in self.active] + list(self.pending)
        self.active.clear()
        self.pending.clear()
        for command in dropped:
            command.finish("cancelled")
        return len(dropped)

    def reset(self) -> None:
        self.stop()
        self.state = ArmState(wrist=self.config.settings["wrist_neutral"])
        self.steps = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.referenced = False
        self.force_sequential = False

    def _plan(self, command: Command, now: float) -> Move:
        s = self.config.settings
        attr = AXIS_FIELD[command.name]
        step_delta = 0.0
        if command.name in "xyz":
            direction, steps, delay = command.args
            effective_sign = -direction if s[f"invert_{command.name}"] else direction
            step_delta = effective_sign * steps
            proposed_steps = self.steps[command.name] + step_delta
            limits = self.config.step_limits[command.name]
            low, high = limits["min"], limits["max"]
            if low is not None and proposed_steps < low - 1e-9:
                raise CommandError(
                    f"{command.name.upper()} minimum step limit exceeded: "
                    f"requested {proposed_steps:.0f}, minimum is {low}")
            if high is not None and proposed_steps > high + 1e-9:
                raise CommandError(
                    f"{command.name.upper()} maximum step limit exceeded: "
                    f"requested {proposed_steps:.0f}, maximum is {high}")
            delta = axis_delta(command, self.config.calibration, s)
            duration = steps * delay * s["delay_factor"] / 1000.0
        else:
            delta = command.args[0] - getattr(self.state, attr)
            duration = abs(delta) / max(s["servo_speed"], 1.0)
        if not (math.isfinite(delta) and math.isfinite(duration)):
            raise CommandError("movement is too large to represent")
        speed = max(s["playback_speed"], 0.01)
        if command.source == "job":
            speed = min(speed, 1.0)  # never outrun real motors during approved jobs
        return Move(command, attr, delta, duration / speed, now, step_delta=step_delta)

    def _start_ready(self, now: float) -> None:
        while self.pending:
            command = self.pending[0]
            if command.name in ("init", "q"):
                if self.active:
                    return
                self.pending.popleft()
                if command.name == "init":
                    self.state = ArmState(wrist=self.config.settings["wrist_neutral"])
                    self.steps = {"x": 0.0, "y": 0.0, "z": 0.0}
                    self.referenced = True
                self.on_start(command)
                command.finish("done")
                self.on_done(command)
                continue
            if self.active and (self.force_sequential
                                or not self.config.settings["simultaneous"]
                                or any(m.attr == AXIS_FIELD[command.name] for m in self.active)):
                return
            self.pending.popleft()
            try:
                move = self._plan(command, now)
            except (CommandError, ArithmeticError) as exc:
                command.finish(f"error: {exc}")
                self.on_done(command)
                continue
            command.status = "running"
            self.active.append(move)
            self.on_start(command)

    def tick(self, now: float) -> bool:
        """Advance animation. Step counts are interpolated with the commanded move."""
        was_busy = self.busy
        self._start_ready(now)
        for move in list(self.active):
            p = 1.0 if move.duration <= 0 else min(1.0, (now - move.start) / move.duration)
            fraction = p - move.progress
            setattr(self.state, move.attr,
                    getattr(self.state, move.attr) + move.delta * fraction)
            if move.command.name in self.steps:
                self.steps[move.command.name] += move.step_delta * fraction
            move.progress = p
            if p >= 1.0:
                self.active.remove(move)
                move.command.finish("done")
                self.on_done(move.command)
        return was_busy


def state_snapshot(engine: MotionEngine, state=None, steps=None) -> dict:
    s, st = engine.config.settings, state or engine.state
    tip = forward_kinematics(st, s)["tip"][:3, 3]
    rel = relative_elbow(st, s["belt_ratio"])
    return {
        "shoulder_deg": round(st.shoulder, 3),
        "elbow_relative_deg": round(rel, 3),
        "forearm_absolute_deg": round(st.shoulder + rel, 3),
        "z_cm": round(st.z, 4),
        "wrist_deg": round(st.wrist, 3),
        "claw_deg": round(st.claw, 3),
        "end_effector_cm": [round(float(v), 3) for v in tip],
        "moving": engine.busy,
        "queued": len(engine.pending),
        "elbow_motor_deg": round(st.elbow, 6),
        "shoulder_exact_deg": round(st.shoulder, 6),
        "steps": {a: int(round(v)) for a, v in (steps or engine.steps).items()},
        "step_positions": {a: round(float(v), 3) for a, v in (steps or engine.steps).items()},
        "referenced": engine.referenced,
        "model": {"settings": dict(s), "calibration": dict(engine.config.calibration),
                  "step_limits": {a: dict(v) for a, v in engine.config.step_limits.items()}},
    }


# =============================================================================
# 4. EXTERNAL CONTROL: HTTP SERVER (background threads)
# =============================================================================
class Bridge:
    """Thread-safe mailbox between network threads and the GUI thread."""

    def __init__(self):
        self.inbox: queue.Queue = queue.Queue(maxsize=2000)
        self._lock = threading.Lock()
        self._snapshot: dict = {}

    def publish(self, snapshot: dict) -> None:
        with self._lock:
            self._snapshot = snapshot

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._snapshot)

    def post(self, kind: str, payload=None) -> bool:
        try:
            self.inbox.put_nowait((kind, payload))
            return True
        except queue.Full:
            return False


def make_server(bridge: Bridge, host: str, port: int, token: str = "") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *args):
            pass  # the GUI has its own log

        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # client went away

        def _handle(self) -> None:
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                # Refuse requests made by web pages open in a browser.
                if self.headers.get("Origin") or \
                        self.headers.get("Sec-Fetch-Site") == "cross-site":
                    return self._reply(403, {"ok": False, "error": "browser cross-origin blocked"})
                if token:
                    given = self.headers.get("X-Token") or params.get("token", [""])[0]
                    if given != token:
                        return self._reply(401, {"ok": False, "error": "bad token"})
                if url.path == "/state":
                    return self._reply(200, {"ok": True, **bridge.snapshot()})
                if url.path == "/stop":
                    sent = bridge.post("stop", self.client_address[0])
                    return self._reply(200 if sent else 503, {"ok": sent})
                if url.path == "/cmd":
                    return self._command(params)
                if url.path == "/script" and self.command == "POST":
                    return self._script()
                return self._reply(404, {"ok": False, "error": "use /cmd, /state or /stop"})
            except (CommandError, ValueError, UnicodeError) as exc:
                bridge.post("log", ("error", f"HTTP rejected: {exc}"))
                self._reply(400, {"ok": False, "error": str(exc)})
            except OSError:
                pass
            except Exception as exc:  # last line of defence for this thread
                bridge.post("log", ("error", f"HTTP handler: {exc!r}"))
                self._reply(500, {"ok": False, "error": "internal error"})

        def _script(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 65536:
                raise CommandError("body must be 1 byte to 64 KiB")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not (isinstance(data, dict) and isinstance(data.get("script"), str)
                    and isinstance(data.get("job_id"), str)):
                raise CommandError('expected {"job_id": "...", "script": "..."}')
            answer: queue.Queue = queue.Queue()
            if not bridge.post("script", (data, answer)):
                return self._reply(503, {"ok": False, "error": "twin is busy"})
            try:
                self._reply(*answer.get(timeout=5))
            except queue.Empty:
                self._reply(503, {"ok": False, "error": "twin did not answer; check /state"})

        def _command(self, params: dict) -> None:
            text = params.get("c", params.get("cmd", [""]))[0]
            if self.command == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= 65536:
                    raise CommandError("body too large (max 64 KiB)")
                body = self.rfile.read(length).decode("utf-8").strip()
                if body.startswith("{"):
                    data = json.loads(body)
                    items = data.get("commands") or [data.get("cmd", "")]
                    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
                        raise CommandError("'cmd' must be a string, 'commands' a list of strings")
                    body = "\n".join(items)
                elif body.startswith(("c=", "cmd=")):
                    form = parse_qs(body)
                    body = form.get("c", form.get("cmd", [""]))[0]
                text = body or text
            commands = parse_block(text, f"http:{self.client_address[0]}")
            if (bridge.snapshot().get("job") or {}).get("running"):
                return self._reply(409, {"ok": False, "error": "a detection job is in progress"})
            if not bridge.post("commands", commands):
                return self._reply(503, {"ok": False, "error": "twin is busy"})
            if params.get("wait", ["0"])[0] == "1":
                deadline = time.monotonic() + 120
                for command in commands:
                    command.done.wait(max(0.0, deadline - time.monotonic()))
                ok = all(c.status == "done" for c in commands)
                return self._reply(200 if ok else 409, {
                    "ok": ok, "results": [{"cmd": c.text, "status": c.status} for c in commands],
                    "state": bridge.snapshot()})
            self._reply(202, {"ok": True, "accepted": [c.text for c in commands]})

        do_GET = _handle
        do_POST = _handle

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        # On Windows, address reuse would let two twins silently share one port.
        allow_reuse_address = os.name != "nt"

    server = Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="http").start()
    return server


def esp32_path(command: Command) -> str:
    """Same endpoints as manual_control.py: /move?axis=x&dir=1&steps=100&delay=4, /w?angle=90."""
    def num(value):
        return str(int(value)) if value == int(value) else str(value)

    params = {}
    if command.name in ("x", "y", "z"):
        direction, steps, delay = command.args
        params = {"axis": command.name, "dir": direction, "steps": steps, "delay": num(delay)}
    elif command.name in ("w", "c"):
        params = {"angle": num(command.args[0])}
    path = "/move" if command.name in ("x", "y", "z") else f"/{command.name}"
    return path + (f"?{urlencode(params)}" if params else "")


class Esp32Link:
    """Sends commands to the ESP32 one at a time, on its own thread."""

    CONNECT_TIMEOUT = 2.0  # seconds to decide the board is not there

    def __init__(self, bridge: Bridge):
        self.bridge = bridge
        self.jobs: queue.Queue = queue.Queue()
        self.generation = 0
        self._active = False
        self._active_lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name="esp32").start()

    @property
    def busy(self) -> bool:
        with self._active_lock:
            active = self._active
        return active or not self.jobs.empty()

    def send(self, host: str, command: Command) -> None:
        moving = command.name in ("x", "y", "z")
        seconds = command.args[1] * command.args[2] / 1000.0 if moving else 0.0
        reply_timeout = min(600.0, 10 + 2 * seconds)  # firmware may reply after the move
        tag = command.id
        self.jobs.put((self.generation, host, esp32_path(command), command.text,
                       reply_timeout, tag))

    def cancel(self) -> None:
        """Drop unsent commands. A command already on the ESP32 will still finish."""
        self.generation += 1

    def _run(self) -> None:
        while True:
            generation, host, path, text, reply_timeout, tag = self.jobs.get()
            if generation != self.generation:
                continue
            with self._active_lock:
                self._active = True
            connection, connected, ok = None, False, False
            try:
                url = urlsplit(host if "://" in host else f"http://{host}")
                if url.scheme != "http" or not url.hostname:
                    raise ValueError("address must look like http://192.168.4.1")
                connection = http.client.HTTPConnection(
                    url.hostname, url.port or 80, timeout=self.CONNECT_TIMEOUT)
                connection.connect()
                connected = True
                connection.sock.settimeout(reply_timeout)
                connection.request("GET", path)
                response = connection.getresponse()
                answer = response.read(200).decode("utf-8", "replace").strip()
                if response.status >= 400:
                    self.bridge.post("log", (
                        "error", f"ESP32 refused '{text}': HTTP {response.status} {answer}"))
                else:
                    ok = True
                    self.bridge.post("log", ("esp", f"ESP32 ok: {text}  {answer}"))
            except Exception as exc:  # network errors come in many types
                problem = "no reply to" if connected else "not reachable, did not send"
                self.bridge.post("log", ("error", f"ESP32 {problem} '{text}': {exc}"))
            finally:
                if connection:
                    connection.close()
                if tag is not None and generation == self.generation:
                    self.bridge.post("esp_result", (tag, ok))
                with self._active_lock:
                    self._active = False


# =============================================================================
# 5. GUI + 3D VIEWPORT
# =============================================================================
STYLE = """
QWidget { background:#11161d; color:#d8e1ea; font-size:13px; }
QGroupBox { border:1px solid #27313d; border-radius:8px; margin-top:14px; padding:8px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; color:#6cc4ff; }
QPushButton { background:#1d2733; border:1px solid #31404f; border-radius:6px; padding:6px 12px; }
QPushButton:hover { background:#27374a; border-color:#4aa8ea; }
QPushButton:pressed { background:#173049; }
QPushButton#stop { background:#b3262e; border-color:#e5555c; color:white; font-weight:bold; }
QPushButton#override:checked { background:#c2650f; border-color:#ffb055; color:white;
  font-weight:bold; }
QPushButton#approve { background:#1f8a4c; border-color:#4fd98a; color:white; }
QPushButton#approve:disabled { background:#1c3327; color:#6f8a7a; }
QPushButton#primary { background:#1769aa; border-color:#4aa8ea; color:white; }
QLineEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox, QComboBox {
  background:#0b0f14; border:1px solid #2b3846; border-radius:5px; padding:4px; }
QLineEdit:focus { border-color:#4aa8ea; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #6b7f94;
  border-radius:3px; background:#0b0f14; }
QCheckBox::indicator:checked { background:#4aa8ea; border-color:#9ed2f7; }
QTabWidget::pane { border:1px solid #27313d; border-radius:6px; }
QTabBar::tab { background:#161e27; padding:7px 14px; margin-right:2px; }
QTabBar::tab:selected { background:#223142; color:#6cc4ff; }
QLabel#value { font-family:Consolas,monospace; font-size:18px; color:#ffd166; }
QMenuBar { background:#161e27; }
QMenuBar::item { padding:5px 12px; background:transparent; }
QMenuBar::item:selected, QMenu::item:selected { background:#223142; color:#6cc4ff; }
QMenu { background:#161e27; border:1px solid #31404f; }
QMenu::item { padding:6px 24px; }
"""

# ---------- credits (shared by both programs) ----------
PROJECT = "OpenSCARA"
GITHUB_URL = "https://github.com/hiteshvhitu/OpenSCARA"
LINKEDIN_URL = "https://www.linkedin.com/in/hitesh-venkatesh/"
QUOTE = '"Science knows no country, because knowledge belongs to humanity, and is the torch which illuminates the world." — Louis Pasteur"'
ABOUT_HTML = f"""
<h2 style="color:#6cc4ff">{PROJECT}</h2>
<p>An open-source, vision-guided SCARA robotic arm platform featuring inverse kinematics, computer vision, ESP32 control, and a real-time digital twin.</p>
<p><b>Developed by Hitesh Venkatesh.</b> Free for anyone and everyone to use, download,
modify and redistribute under the MIT License. Please keep the copyright notice.</p>
<p style="color:#ffd166"><i>&ldquo;<centre>{QUOTE}</center>&rdquo;</i></p>
<h3 style="color:#6cc4ff">Need help? Ask me, free of cost</h3>
<p>Stuck with robotics or electronics? Message me on LinkedIn. Engineer to engineer: I dream
to grow together, and I am happy to learn and help any time.</p>
<p>Source code: <a style="color:#6cc4ff" href="{GITHUB_URL}">{GITHUB_URL}</a><br>
My other work: <a style="color:#6cc4ff" href="{LINKEDIN_URL}">{LINKEDIN_URL}</a></p>
<h3 style="color:#ffb055">Safety warnings</h3>
<ul><li>This software moves real hardware. Keep hands and loose items clear.</li>
<li>There are no encoders: the arm's position is assumed, not measured.</li>
<li>STOP cannot recall a move already sent to the ESP32. Keep a power switch within reach.</li>
<li>Test with Dry run first. Never leave a powered arm unattended.</li>
<li>Programs talk over a local HTTP API without encryption. Use trusted networks only.</li></ul>
<h3 style="color:#ffb055">Disclaimer</h3>
<p>Provided &ldquo;as is&rdquo;, without warranty of any kind. You use it at your own risk. I am not
responsible for damage, injury or loss, or for any misuse, malicious modification or malicious
redistribution of this software. Get the original only from the GitHub link above.</p>
"""


def add_about_menu(window):
    """Top-bar About menu. The dialog is non-modal so STOP stays usable."""
    from PySide6 import QtCore, QtGui, QtWidgets as W

    def show():
        dialog = W.QDialog(window)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(f"About {PROJECT}")
        dialog.resize(620, 640)
        text = W.QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setHtml(ABOUT_HTML)
        layout = W.QVBoxLayout(dialog)
        layout.addWidget(text)
        close = W.QPushButton("Close")
        close.clicked.connect(dialog.close)
        layout.addWidget(close)
        dialog.show()

    menu = window.menuBar().addMenu("About")
    menu.addAction(f"About {PROJECT}", show)
    for title, url in (("Source code on GitHub", GITHUB_URL),
                       ("Ask for help on LinkedIn", LINKEDIN_URL)):
        menu.addAction(title, lambda u=url: QtGui.QDesktopServices.openUrl(QtCore.QUrl(u)))

FLOOR = -12.0
RAIL_TOP = 12.0
RAIL_X = -3.4


def build_app(args, config: Config):
    """GUI imports live here so --send and --selftest work without a display."""
    os.environ.setdefault("QT_API", "pyside6")
    import pyvista as pv
    from pyvistaqt import QtInteractor
    from PySide6 import QtCore, QtGui, QtWidgets as W

    class CommandLine(W.QLineEdit):
        """Line edit with Up/Down history."""

        def __init__(self):
            super().__init__()
            self.history, self.index = [], 0
            self.setPlaceholderText("x 1 100 4   |   w 90   |   c 60   |   init   (Enter to run)")

        def remember(self, text):
            self.history.append(text)
            self.index = len(self.history)

        def keyPressEvent(self, event):
            step = {QtCore.Qt.Key.Key_Up: -1, QtCore.Qt.Key.Key_Down: 1}.get(event.key())
            if step and self.history:
                self.index = max(0, min(len(self.history), self.index + step))
                self.setText(self.history[self.index] if self.index < len(self.history) else "")
            else:
                super().keyPressEvent(event)

    class Scene:
        """Creates each mesh once; animation only changes actor transforms."""

        def __init__(self, plotter):
            self.plotter = plotter
            self.moving = []   # (actor, frame name, local offset matrix)
            self.fingers = []
            self.trail = deque(maxlen=600)
            self.show_trail = True

        def add(self, mesh, color, frame=None, local=None, **kw):
            actor = self.plotter.add_mesh(
                mesh, color=color, smooth_shading=True, split_sharp_edges=True,
                reset_camera=False, render=False, **kw)
            if frame:
                self.moving.append((actor, frame, np.eye(4) if local is None else local))
            return actor

        def build(self, settings):
            p = self.plotter
            L1 = settings["upper_arm_length"]
            L2 = settings["forearm_length"]
            grip = settings["grip_length"]
            p.clear_actors()
            self.moving, self.fingers = [], []
            self.trail.clear()
            vertical = settings["plane"] == "vertical"
            axis = (0, 1, 0) if vertical else (0, 0, 1)

            def cyl(center, direction, radius, height):
                return pv.Cylinder(center=center, direction=direction, radius=radius,
                                   height=height, resolution=48).triangulate()

            def box(x0, x1, y0, y1, z0, z1):
                return pv.Box(bounds=(x0, x1, y0, y1, z0, z1))

            # floor grid and base coordinate axes
            floor = pv.Plane(center=(4, 0, FLOOR), i_size=52, j_size=52,
                             i_resolution=26, j_resolution=26)
            self.plotter.add_mesh(floor, style="wireframe", color="#2a3846",
                                  reset_camera=False, render=False, lighting=False)
            for direction, color, label in (((1, 0, 0), "#ff5c5c", "X forward"),
                                            ((0, 1, 0), "#5ee27a", "Y left"),
                                            ((0, 0, 1), "#5aa9ff", "Z up")):
                origin = np.array((RAIL_X, -9.0, FLOOR + 0.1))
                self.add(pv.Arrow(start=origin, direction=direction, scale=7,
                                  shaft_radius=0.03, tip_radius=0.08), color)
                p.add_point_labels([origin + np.array(direction) * 8], [label], text_color=color,
                                   font_size=13, shape=None, show_points=False,
                                   always_visible=True, reset_camera=False, render=False)

            # stationary: base and lead-screw rails
            self.add(box(RAIL_X - 3, RAIL_X + 3, -3.5, 3.5, FLOOR, FLOOR + 1.2), "#4b5663")
            height = RAIL_TOP - FLOOR
            mid = (RAIL_TOP + FLOOR) / 2
            self.add(cyl((RAIL_X, 0, mid), (0, 0, 1), 0.28, height), "#c9ced6",
                     specular=0.8)
            for y in (-1.6, 1.6):
                self.add(cyl((RAIL_X, y, mid), (0, 0, 1), 0.18, height), "#8a94a1")
            for z in np.arange(FLOOR + 1.5, RAIL_TOP, 0.55):  # screw thread
                self.add(pv.Disc(center=(RAIL_X, 0, z), inner=0.27, outer=0.42,
                                 normal=(0, 0.12, 1), c_res=24), "#77808c")
            self.add(box(RAIL_X - 1, RAIL_X + 1, -2.2, 2.2, RAIL_TOP, RAIL_TOP + 0.6), "#4b5663")

            # carriage + bracket (moves with Z only when the lead screw carries the arm)
            frame = "carriage"
            self.add(box(RAIL_X - 0.8, RAIL_X + 0.8, -2.2, 2.2, -1.9, -0.7), "#e59a2f", frame)
            self.add(box(RAIL_X, 0.6, -0.9, 0.9, -1.9, -1.2), "#e59a2f", frame)
            self.add(cyl((0, 0, -0.75), (0, 0, 1), 1.35, 0.9), "#59636f", frame)

            # upper arm
            self.add(cyl((0, 0, 0), axis, 1.15, 1.7), "#59636f", "shoulder")
            self.add(cyl((L1 / 2, 0, 0), (1, 0, 0), 0.65, L1), "#2f8fd8", "shoulder")
            self.add(cyl((0, 0, 0), axis, 0.28, 2.3), "#ffe066", "shoulder")   # joint centre
            # elbow + forearm
            self.add(cyl((0, 0, 0), axis, 0.95, 1.6), "#59636f", "elbow")
            self.add(cyl((0, 0, 0), axis, 0.25, 2.2), "#ffe066", "elbow")
            self.add(cyl((L2 / 2, 0, 0), (1, 0, 0), 0.52, L2), "#35b886", "elbow")
            # wrist + downward-facing claw
            self.add(cyl((0, 0, 0), axis, 0.7, 1.4), "#8e6bd1", "wrist")
            self.add(cyl((0, 0, 0), axis, 0.2, 1.9), "#ffe066", "wrist")
            self.add(box(-0.85, 0.85, -1.25, 1.25, -0.75, -0.25), "#8e6bd1", "wrist")
            for side in (-1, 1):
                finger = self.add(box(-0.17, 0.17, -0.17, 0.17, -grip, -0.75),
                                  "#f26b5e", "wrist")
                self.fingers.append((len(self.moving) - 1, side, finger))

        def update(self, state, settings):
            frames = forward_kinematics(state, settings)
            gap = claw_gap(state, settings)
            for index, side, actor in self.fingers:
                self.moving[index] = (actor, "wrist", translate(y=side * gap / 2 + side * 0.17))
            for actor, frame, local in self.moving:
                actor.user_matrix = frames[frame] @ local
            tip = frames["tip"][:3, 3].copy()
            if not self.trail or np.linalg.norm(self.trail[-1] - tip) > 0.15:
                self.trail.append(tip)
                self.draw_trail()

        def draw_trail(self):
            self.plotter.remove_actor("trail", render=False)
            if self.show_trail and len(self.trail) > 1:
                self.plotter.add_mesh(pv.lines_from_points(np.array(self.trail)), name="trail",
                                      color="#ffd166", line_width=2, lighting=False,
                                      reset_camera=False, render=False)

        def view(self, which):
            focus = (4.0, 0.0, -2.0)
            offsets = {"iso": (36, -44, 34), "top": (0, 0, 70), "front": (70, 0, 0),
                       "side": (0, -70, 0)}
            position = tuple(f + o for f, o in zip(focus, offsets[which]))
            up = (1, 0, 0) if which == "top" else (0, 0, 1)
            self.plotter.camera_position = [position, focus, up]
            self.plotter.reset_camera_clipping_range()
            self.plotter.render()

    class MainWindow(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"{PROJECT} - Digital Twin")
            add_about_menu(self)
            # self.showMaximized()
            self.bridge = Bridge()
            self.engine = MotionEngine(config, self.on_start, self.on_done)
            self.engine.reset()
            self.esp32 = Esp32Link(self.bridge)
            self.server = None
            self.override = False  # manual override always starts OFF
            self.job = None          # current / last detection-engine job
            self.unavailable = False  # user switched the twin to DEACTIVE
            self.approval = QtCore.QTimer(self)
            self.approval.setSingleShot(True)
            self.approval.timeout.connect(lambda: self.guard(self.approval_expired))
            self._last_error = ""
            self._reset_home_active = False
            self._reset_home_failed = False

            self.plotter = QtInteractor(self, auto_update=False)
            self.plotter.set_background("#0d1218", top="#1b2635")
            self.scene = Scene(self.plotter)
            self._build_ui()
            self.scene.build(config.settings)
            self.scene.view("iso")
            self.refresh()

            if config.warning:
                self.log("error", config.warning)
            self.start_server()

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(16)

        # ---------- UI construction ----------
        def button(self, text, slot, name=""):
            b = W.QPushButton(text)
            b.setObjectName(name)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False: self.guard(slot))
            return b

        def _build_ui(self):
            central = W.QWidget()
            self.setCentralWidget(central)
            root = W.QVBoxLayout(central)

            top = W.QHBoxLayout()
            top.addWidget(self.button("Initialize", lambda: self.run_text("init"), "primary"))
            top.addWidget(self.button("Reset arm", self.reset_arm))
            for label, key in (("Reset camera", "iso"), ("Top", "top"),
                               ("Front", "front"), ("Side", "side")):
                top.addWidget(self.button(label, lambda k=key: self.scene.view(k)))
            trail = W.QCheckBox("Tip trail")
            trail.setChecked(True)
            trail.toggled.connect(self.toggle_trail)
            top.addWidget(trail)
            top.addWidget(self.button("Clear trail", self.clear_trail))
            self.override_button = W.QPushButton("Manual override: OFF")
            self.override_button.setObjectName("override")
            self.override_button.setCheckable(True)
            self.override_button.setAutoDefault(False)
            self.override_button.toggled.connect(
                lambda v: self.guard(lambda: self.toggle_override(v)))
            top.addWidget(self.override_button)
            top.addStretch(1)
            self.link_label = W.QLabel()
            self.link_label.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            top.addWidget(self.link_label)
            self.state_button = self.button("DEACTIVE", self.toggle_available)
            self.state_button.setMinimumWidth(130)
            top.addWidget(self.state_button)
            top.addWidget(self.button("STOP  (Esc)", self.stop_all, "stop"))
            root.addLayout(top)
            QtGui.QShortcut(QtGui.QKeySequence("Escape"), self,
                            activated=lambda: self.guard(self.stop_all))

            split = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
            left = W.QSplitter(QtCore.Qt.Orientation.Vertical)
            left.addWidget(self.plotter.interactor)
            left.addWidget(self._console())
            left.setSizes([600, 190])
            tabs = W.QTabWidget()
            tabs.addTab(self._status_tab(), "Status")
            tabs.addTab(self._jog_tab(), "Jog")
            tabs.addTab(self._calibration_tab(), "Calibration")
            tabs.addTab(self._settings_tab(), "Setup")
            tabs.setMinimumWidth(390)
            split.addWidget(left)
            split.addWidget(tabs)
            split.setStretchFactor(0, 1)
            split.setSizes([950, 410])
            root.addWidget(split, 1)

        def _console(self):
            box = W.QWidget()
            layout = W.QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            self.log_view = W.QPlainTextEdit()
            self.log_view.setReadOnly(True)
            self.log_view.setMaximumBlockCount(1000)
            self.entry = CommandLine()
            self.entry.returnPressed.connect(lambda: self.guard(self.submit_entry))
            layout.addWidget(self.log_view)
            layout.addWidget(self.entry)
            return box

        def _status_tab(self):
            page = W.QWidget()
            grid = W.QGridLayout(page)
            self.values = {}
            rows = [("shoulder_deg", "Shoulder angle", "°"),
                    ("elbow_relative_deg", "Elbow relative", "°"),
                    ("forearm_absolute_deg", "Forearm absolute", "°"),
                    ("z_cm", "Z displacement", " cm"),
                    ("wrist_deg", "Claw rotation (wrist)", "°"),
                    ("claw_deg", "Claw servo", "°"),
                    ("end_effector_cm", "End effector X, Y, Z (cm)", ""),
                    ("steps_x", "Shoulder X steps", " steps"),
                    ("steps_y", "Elbow Y steps", " steps"),
                    ("steps_z", "Lead screw Z steps", " steps"),
                    ("queued", "Queued commands", "")]
            for row, (key, title, unit) in enumerate(rows):
                value = W.QLabel("-")
                value.setObjectName("value")
                grid.addWidget(W.QLabel(title), row, 0)
                grid.addWidget(value, row, 1, QtCore.Qt.AlignmentFlag.AlignRight)
                self.values[key] = (value, unit)
            self.warn_label = W.QLabel()
            self.warn_label.setWordWrap(True)
            self.warn_label.setStyleSheet("color:#ff9f68")
            grid.addWidget(self.warn_label, len(rows), 0, 1, 2)
            grid.setRowStretch(len(rows) + 1, 1)
            return page

        def _jog_tab(self):
            page = W.QWidget()
            layout = W.QVBoxLayout(page)
            stepper = W.QGroupBox("Stepper motors")
            grid = W.QGridLayout(stepper)
            self.jog_steps, self.jog_delay = W.QSpinBox(), W.QSpinBox()
            self.jog_steps.setRange(0, 1_000_000)
            self.jog_steps.setValue(100)
            self.jog_delay.setRange(0, 10_000)
            self.jog_delay.setValue(4)
            grid.addWidget(W.QLabel("Steps"), 0, 0)
            grid.addWidget(self.jog_steps, 0, 1, 1, 2)
            grid.addWidget(W.QLabel("Delay (ms)"), 1, 0)
            grid.addWidget(self.jog_delay, 1, 1, 1, 2)
            for row, (axis, title) in enumerate((("x", "Shoulder X"), ("y", "Elbow Y"),
                                                 ("z", "Lead screw Z")), 2):
                grid.addWidget(W.QLabel(title), row, 0)
                for col, direction in ((1, -1), (2, 1)):
                    grid.addWidget(self.button(
                        f"{axis.upper()} {'+' if direction > 0 else '−'}",
                        lambda a=axis, d=direction: self.run_text(
                            f"{a} {d} {self.jog_steps.value()} {self.jog_delay.value()}")),
                        row, col)
            layout.addWidget(stepper)

            servos = W.QGroupBox("Servos (command sent on release)")
            form = W.QFormLayout(servos)
            self.sliders, self.readouts = {}, {}
            for name, title in (("w", "Wrist"), ("c", "Claw")):
                slider = W.QSlider(QtCore.Qt.Orientation.Horizontal)
                slider.setRange(0, 180)
                readout = W.QLabel()
                slider.valueChanged.connect(lambda v, r=readout: r.setText(f"{v}°"))
                slider.actionTriggered.connect(
                    lambda _a, n=name, s=slider: QtCore.QTimer.singleShot(
                        0, lambda: None if s.isSliderDown() else self.servo(n, s)))
                slider.sliderReleased.connect(lambda n=name, s=slider: self.servo(n, s))
                row = W.QHBoxLayout()
                row.addWidget(slider)
                row.addWidget(readout)
                form.addRow(title, row)
                self.sliders[name], self.readouts[name] = slider, readout
            layout.addWidget(servos)

            script = W.QGroupBox("Script (one command per line)")
            inner = W.QVBoxLayout(script)
            self.script = W.QPlainTextEdit("x 1 150 4\ny 1 100 4\nz 1 400 4")
            inner.addWidget(self.script)
            row = W.QHBoxLayout()
            row.addWidget(self.button("Run Script", self.run_script, "primary"))
            self.approve_button = self.button("Approve", self.approve_job, "approve")
            self.approve_button.setEnabled(False)
            row.addWidget(self.approve_button)
            self.auto_box = W.QCheckBox("Auto Approve")  # always starts OFF
            self.auto_box.toggled.connect(lambda v: self.guard(lambda: self.auto_changed(v)))
            row.addWidget(self.auto_box)
            inner.addLayout(row)
            self.job_label = W.QLabel("No detection job yet")
            self.job_label.setWordWrap(True)
            inner.addWidget(self.job_label)
            layout.addWidget(script, 1)
            return page

        def _calibration_tab(self):
            area = W.QScrollArea()
            area.setWidgetResizable(True)
            page = W.QWidget()
            layout = W.QVBoxLayout(page)
            layout.addWidget(self._servo_group())
            layout.addWidget(self._belt_group())
            layout.addWidget(self._step_limits_group())
            note = W.QLabel("Command a known number of steps on the REAL arm, measure the "
                            "movement, add it here. Defaults are placeholders.")
            note.setWordWrap(True)
            layout.addWidget(note)
            form = W.QFormLayout()
            self.cal_axis = W.QComboBox()
            for label, key in (("Shoulder forward (°)", "x+"), ("Shoulder reverse (°)", "x-"),
                               ("Elbow forward (°)", "y+"), ("Elbow reverse (°)", "y-"),
                               ("Z forward (cm)", "z+"), ("Z reverse (cm)", "z-")):
                self.cal_axis.addItem(label, key)
            self.cal_axis.currentIndexChanged.connect(lambda _: self.guard(self.show_calibration))
            self.cal_steps, self.cal_measured = W.QDoubleSpinBox(), W.QDoubleSpinBox()
            for spin, value in ((self.cal_steps, 200), (self.cal_measured, 20)):
                spin.setRange(0, 10_000_000)
                spin.setDecimals(3)
                spin.setValue(value)
            self.cal_ratio = W.QDoubleSpinBox()
            self.cal_ratio.setRange(0.0001, 10_000_000)
            self.cal_ratio.setDecimals(4)
            form.addRow("Axis", self.cal_axis)
            form.addRow("Commanded steps", self.cal_steps)
            form.addRow("Measured movement", self.cal_measured)
            form.addRow("Steps per unit", self.cal_ratio)
            layout.addLayout(form)
            row = W.QHBoxLayout()
            row.addWidget(self.button("Add measurement", self.add_sample, "primary"))
            row.addWidget(self.button("Save ratio", self.save_ratio))
            row.addWidget(self.button("Clear", self.clear_samples))
            layout.addLayout(row)
            self.cal_info = W.QPlainTextEdit()
            self.cal_info.setReadOnly(True)
            self.cal_info.setMinimumHeight(140)
            layout.addWidget(self.cal_info, 1)
            self.show_calibration()
            area.setWidget(page)
            return area

        def _step_limits_group(self):
            group = W.QGroupBox("Stepper travel limits (steps from reference)")
            layout = W.QVBoxLayout(group)
            note = W.QLabel(
                "Set the permitted cumulative step positions for each motor. "
                "You can type limits manually or capture the current tracked position. "
                "The reference position is 0. Blank limits are not enforced. "
                "At startup, the twin assumes the physical arm is already at that reference; "
                "there are no encoders to verify it."
            )
            note.setWordWrap(True)
            layout.addWidget(note)

            form = W.QFormLayout()
            self.limit_axis = W.QComboBox()
            self.limit_axis.addItem("Shoulder (X)", "x")
            self.limit_axis.addItem("Elbow (Y)", "y")
            self.limit_axis.addItem("Lead screw (Z)", "z")
            self.limit_axis.currentIndexChanged.connect(
                lambda _: self.guard(self.show_step_limits))
            form.addRow("Motor", self.limit_axis)

            self.limit_position_label = W.QLabel("0 steps")
            self.limit_position_label.setObjectName("value")
            form.addRow("Current tracked position", self.limit_position_label)

            self.limit_min_edit = W.QLineEdit()
            self.limit_min_edit.setPlaceholderText("Minimum step position")
            capture_min = W.QPushButton("Capture current")
            capture_min.setAutoDefault(False)
            capture_min.clicked.connect(lambda: self.guard(self.capture_step_limit("min")))
            min_row = W.QHBoxLayout()
            min_row.addWidget(self.limit_min_edit, 1)
            min_row.addWidget(capture_min)
            form.addRow("Minimum", min_row)

            self.limit_max_edit = W.QLineEdit()
            self.limit_max_edit.setPlaceholderText("Maximum step position")
            capture_max = W.QPushButton("Capture current")
            capture_max.setAutoDefault(False)
            capture_max.clicked.connect(lambda: self.guard(self.capture_step_limit("max")))
            max_row = W.QHBoxLayout()
            max_row.addWidget(self.limit_max_edit, 1)
            max_row.addWidget(capture_max)
            form.addRow("Maximum", max_row)
            layout.addLayout(form)

            save_row = W.QHBoxLayout()
            save_row.addStretch(1)
            save_row.addWidget(self.button("Save step limits", self.save_step_limits, "primary"))
            layout.addLayout(save_row)
            self.show_step_limits()
            return group

        def show_step_limits(self):
            axis = self.limit_axis.currentData()
            limits = config.step_limits[axis]
            self.limit_min_edit.setText("" if limits["min"] is None else str(limits["min"]))
            self.limit_max_edit.setText("" if limits["max"] is None else str(limits["max"]))
            self.update_step_position_label()

        def update_step_position_label(self):
            if not hasattr(self, "limit_position_label"):
                return
            axis = self.limit_axis.currentData()
            value = self.engine.step_positions[axis]
            self.limit_position_label.setText(f"{value:+.0f} steps")

        def capture_step_limit(self, bound):
            self.require_idle()
            axis = self.limit_axis.currentData()
            value = int(round(self.engine.step_positions[axis]))
            edit = self.limit_min_edit if bound == "min" else self.limit_max_edit
            edit.setText(str(value))
            self.log("ok", f"Captured {axis.upper()} {bound} limit at {value} steps")

        def save_step_limits(self):
            self.require_idle()
            axis = self.limit_axis.currentData()
            low_text = self.limit_min_edit.text().strip()
            high_text = self.limit_max_edit.text().strip()
            try:
                low = int(low_text) if low_text else None
                high = int(high_text) if high_text else None
            except ValueError:
                raise CommandError("step limits must be whole numbers") from None
            if low is not None and high is not None and low >= high:
                raise CommandError("minimum step limit must be lower than maximum")
            if low is not None and low > 0:
                raise CommandError("the permitted range must include the reference position 0")
            if high is not None and high < 0:
                raise CommandError("the permitted range must include the reference position 0")
            if low is not None and self.engine.step_positions[axis] < low - 1e-9:
                raise CommandError("current position is below the proposed minimum")
            if high is not None and self.engine.step_positions[axis] > high + 1e-9:
                raise CommandError("current position is above the proposed maximum")
            config.step_limits[axis] = {"min": low, "max": high}
            config.save()
            self.show_step_limits()
            self.log("ok", f"{axis.upper()} step limits saved: min={low}, max={high}")

        def _servo_group(self):
            group = W.QGroupBox("Wrist and claw servos")
            form = W.QFormLayout(group)
            invert = W.QCheckBox("Invert wrist direction (unticked = normal)")
            invert.setChecked(config.settings["invert_wrist"])
            invert.toggled.connect(lambda v: self.set_setting("invert_wrist", v))
            form.addRow(invert)
            for key, title in (("wrist_neutral", "Wrist straight at (°)"),
                               ("claw_open", "Claw OPEN angle (°)"),
                               ("claw_closed", "Claw CLOSED angle (°)")):
                spin = W.QDoubleSpinBox()
                spin.setRange(0, 180)
                spin.setDecimals(0)
                spin.setValue(config.settings[key])
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda v, k=key: self.set_setting(k, v))
                form.addRow(title, spin)
            row = W.QHBoxLayout()
            for title, key in (("Test open", "claw_open"), ("Test close", "claw_closed")):
                row.addWidget(self.button(
                    title, lambda k=key: self.run_text(f"c {config.settings[k]:g}")))
            form.addRow(row)
            note = W.QLabel("The solver engine uses these values too. To test on the real "
                            "arm, turn Manual override ON.")
            note.setWordWrap(True)
            form.addRow(note)
            return group

        def _belt_group(self):
            group = W.QGroupBox("Belt coupling (shoulder → elbow)")
            layout = W.QVBoxLayout(group)
            note = W.QLabel("Turn ONLY the shoulder on the real arm, then measure how far the "
                            "elbow bent relative to the upper arm. 1.0 = the forearm keeps "
                            "pointing the same way.")
            note.setWordWrap(True)
            layout.addWidget(note)
            form = W.QFormLayout()
            self.belt_ratio, self.belt_shoulder, self.belt_elbow = (
                W.QDoubleSpinBox(), W.QDoubleSpinBox(), W.QDoubleSpinBox())
            for spin, value, high in ((self.belt_ratio, config.settings["belt_ratio"], 10),
                                      (self.belt_shoulder, 90, 3600),
                                      (self.belt_elbow, 90, 3600)):
                spin.setRange(0, high)
                spin.setDecimals(4 if spin is self.belt_ratio else 2)
                spin.setSingleStep(0.01 if spin is self.belt_ratio else 1)
                spin.setValue(value)
            form.addRow("Belt ratio", self.belt_ratio)
            form.addRow("Shoulder turned (°)", self.belt_shoulder)
            form.addRow("Elbow bent (°)", self.belt_elbow)
            layout.addLayout(form)
            row = W.QHBoxLayout()
            row.addWidget(self.button("Save ratio", self.save_belt, "primary"))
            row.addWidget(self.button("Add measurement", self.add_belt_sample))
            row.addWidget(self.button("Clear", self.clear_belt_samples))
            layout.addLayout(row)
            self.belt_info = W.QLabel()
            self.belt_info.setWordWrap(True)
            layout.addWidget(self.belt_info)
            self.show_belt()
            return group

        def _settings_tab(self):
            area = W.QScrollArea()
            area.setWidgetResizable(True)
            page = W.QWidget()
            layout = W.QVBoxLayout(page)
            s = config.settings

            dimensions = W.QGroupBox("Arm dimensions (cm)")
            dim_form = W.QFormLayout(dimensions)
            for key, title, low in (("upper_arm_length", "Upper arm length", 0.01),
                                    ("forearm_length", "Forearm length", 0.01),
                                    ("grip_length", "Claw length", 0.8)):
                spin = W.QDoubleSpinBox()
                spin.setRange(low, 10000)
                spin.setDecimals(2)
                spin.setValue(s[key])
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda v, k=key: self.set_setting(k, v, True))
                dim_form.addRow(title, spin)
            layout.addWidget(dimensions)

            mech = W.QGroupBox("Mechanics (match your real arm)")
            form = W.QFormLayout(mech)
            for key, title, options in (
                    ("plane", "Arm swings in", (("Horizontal (SCARA)", "horizontal"),
                                                ("Vertical plane", "vertical"))),
                    ("z_target", "Lead screw moves", (("Whole arm", "arm"),
                                                      ("Wrist + claw only", "wrist")))):
                combo = W.QComboBox()
                for text, data in options:
                    combo.addItem(text, data)
                combo.setCurrentIndex(max(0, combo.findData(s[key])))
                combo.currentIndexChanged.connect(
                    lambda _, k=key, c=combo: self.set_setting(k, c.currentData(), True))
                form.addRow(title, combo)
            for key, title in (("invert_x", "Invert shoulder"), ("invert_y", "Invert elbow"),
                               ("invert_z", "Invert Z")):
                check = W.QCheckBox()
                check.setChecked(s[key])
                check.toggled.connect(lambda v, k=key: self.set_setting(k, v))
                form.addRow(title, check)
            layout.addWidget(mech)

            tune = W.QGroupBox("Motion")
            form = W.QFormLayout(tune)
            for key, title, low, high in (
                    ("delay_factor", "Delay cycles per step", 0, 100),
                    ("servo_speed", "Servo speed (°/s)", 1, 2000),
                    ("playback_speed", "Playback speed (×)", 0.05, 100)):
                spin = W.QDoubleSpinBox()
                spin.setRange(low, high)
                spin.setDecimals(2)
                spin.setValue(s[key])
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda v, k=key: self.set_setting(k, v))
                form.addRow(title, spin)
            together = W.QCheckBox()
            together.setChecked(s["simultaneous"])
            together.toggled.connect(lambda v: self.set_setting("simultaneous", v))
            form.addRow("Move axes simultaneously", together)
            layout.addWidget(tune)

            hardware = W.QGroupBox("ESP32 (used when Manual override is ON)")
            form = W.QVBoxLayout(hardware)
            self.esp_host = W.QLineEdit(s["esp32_host"])
            self.esp_host.editingFinished.connect(
                lambda: self.set_setting("esp32_host", self.esp_host.text().strip()))
            forward = W.QCheckBox("Also forward commands from the HTTP API")
            forward.setChecked(s["esp32_forward_api"])
            forward.toggled.connect(lambda v: self.set_setting("esp32_forward_api", v))
            warning = W.QLabel("Leave this unticked with manual_control.py: it already sends "
                               "to the ESP32, so the arm would move twice.")
            warning.setWordWrap(True)
            form.addWidget(W.QLabel("Address"))
            form.addWidget(self.esp_host)
            form.addWidget(forward)
            form.addWidget(warning)
            layout.addWidget(hardware)
            jobs = W.QGroupBox("Detection-engine jobs")
            form = W.QFormLayout(jobs)
            dry = W.QCheckBox("Dry run (do NOT move the real arm)")
            dry.setChecked(s["job_dry_run"])
            dry.toggled.connect(lambda v: self.set_setting("job_dry_run", v))
            form.addRow(dry)
            for key, title in (("approval_timeout", "Approval timeout (s)"),
                               ("job_settle", "Pause between commands (s)"),
                               ("x_min", "Shoulder min (°)"), ("x_max", "Shoulder max (°)"),
                               ("y_min", "Elbow relative min (°)"),
                               ("y_max", "Elbow relative max (°)"),
                               ("z_min", "Z min (cm)"), ("z_max", "Z max (cm)")):
                spin = W.QDoubleSpinBox()
                spin.setRange(0 if key in ("approval_timeout", "job_settle") else -3600, 3600)
                spin.setValue(s[key])
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(lambda v, k=key: self.set_setting(k, v))
                form.addRow(title, spin)
            layout.addWidget(jobs)
            layout.addStretch(1)
            area.setWidget(page)
            return area

        # ---------- detection-engine jobs ----------
        def job_running(self):
            return bool(self.job) and self.job["status"] in (
                "simulating", "awaiting_approval", "executing")

        def require_idle(self):
            if self.job_running():
                raise CommandError("A detection job is in progress (STOP cancels it)")
            if self.engine.busy or self.esp32.busy or self._reset_home_active:
                raise CommandError("Wait until the Twin and ESP32 are completely idle")

        def status(self):
            if (self.job_running() or self.engine.busy or self.esp32.busy
                    or self._reset_home_active):
                return "BUSY"
            return "DEACTIVE" if self.unavailable or not self.engine.referenced else "ACTIVE"

        def publish(self):
            job = self.job or {}
            real = job.get("real") if job.get("status") in (
                "simulating", "awaiting_approval") else None
            snapshot = state_snapshot(self.engine, *(real or ()))
            status = self.status()
            snapshot["status"] = status
            snapshot["job"] = {k: job[k] for k in ("id", "status", "message")} if job else None
            if job:
                snapshot["job"]["running"] = self.job_running()
            self.bridge.publish(snapshot)
            text = status
            if status == "DEACTIVE" and not self.engine.referenced:
                text = "DEACTIVE (run init)"
            if self.state_button.text() != text:
                color = {"ACTIVE": "#1f8a4c", "DEACTIVE": "#b3262e", "BUSY": "#d98a0b"}[status]
                self.state_button.setText(text)
                self.state_button.setStyleSheet(
                    f"background:{color}; color:white; font-weight:bold;")
            self.state_button.setEnabled(status != "BUSY")
            self.override_button.setEnabled(not self.job_running())
            self.approve_button.setEnabled(job.get("status") == "awaiting_approval")
            return snapshot

        def toggle_available(self):
            self.unavailable = not self.unavailable
            if not self.unavailable and not self.engine.referenced:
                self.log("error", "Put the arm in its reference pose, then press Initialize")

        def receive_script(self, data):
            if self.status() != "ACTIVE":
                return 409, {"ok": False, "error": f"twin is {self.status()}"}
            try:
                commands = parse_block(data["script"], "engine")
                if len(commands) > MotionEngine.MAX_QUEUE:
                    raise CommandError(f"script has too many commands (maximum {MotionEngine.MAX_QUEUE})")
                check_script(commands, self.engine.state, config.calibration, config.settings,
                             self.engine.step_positions, config.step_limits)
            except CommandError as exc:
                self.log("error", f"Job rejected: {exc}")
                return 400, {"ok": False, "error": str(exc)}
            self.override_button.setChecked(False)
            self.job = {"id": data["job_id"], "status": "", "message": "",
                        "commands": commands}
            self.script.setPlainText("\n".join(c.text for c in commands))
            self.script.setReadOnly(True)
            self.findChild(W.QTabWidget).setCurrentIndex(1)  # show Approve
            self.simulate()
            self.publish()  # /state must show the job before we reply
            return 200, {"ok": True, "job_id": data["job_id"]}

        def set_job(self, status, message):
            self.job.update(status=status, message=message)
            self.job_label.setText(f"Job {self.job['id'][:8]}: {message}")
            self.log("ok" if status != "failed" else "error", f"Job: {message}")

        def simulate(self):
            self.approval.stop()
            self.job["real"] = (replace(self.engine.state), dict(self.engine.steps))
            self.job["simulation_error"] = None
            self.engine.force_sequential = True  # preview the same line-by-line order as execution
            self.set_job("simulating", "simulating (nothing is sent to the arm)")
            self.submit([parse_command(c.text, "sim") for c in self.job["commands"]])

        def restore_real_pose(self):
            state, steps = self.job["real"]
            self.engine.state, self.engine.steps = replace(state), dict(steps)
            self.engine.force_sequential = False
            self.scene.trail.clear()
            self.refresh()

        def approval_expired(self):
            if self.auto_box.isChecked():
                self.approve_job()

        def auto_changed(self, enabled):
            if enabled and self.job and self.job["status"] == "awaiting_approval":
                self.approval.start(int(config.settings["approval_timeout"] * 1000))

        def approve_job(self):
            if not self.job or self.job["status"] != "awaiting_approval":
                return
            self.approval.stop()
            self.job.update(queue=deque(self.job["commands"]), current=None,
                            waiting=None, ready_at=0.0)
            self.set_job("executing", "executing (DRY RUN, arm not moving)"
                         if config.settings["job_dry_run"] else "executing on the real arm")

        def job_tick(self, now):
            if not self.job_running():
                return
            if self.job["status"] == "simulating" and not self.engine.busy:
                if self.job.get("simulation_error"):
                    self.finish_job("failed", f"simulation rejected: {self.job['simulation_error']}")
                    return
                self.restore_real_pose()
                self.set_job("awaiting_approval", "simulated, waiting for approval")
                self.approval.start(int(config.settings["approval_timeout"] * 1000))
            elif self.job["status"] == "executing":
                current = self.job["current"]
                if current:
                    if current.status.startswith(("error", "rejected")):
                        self.finish_job("failed", current.status)
                    elif current.done.is_set() and self.job["waiting"] is None:
                        pause = 0 if config.settings["job_dry_run"] else config.settings["job_settle"]
                        self.job.update(current=None, ready_at=now + pause)
                elif now >= self.job["ready_at"]:
                    if not self.job["queue"]:
                        self.finish_job("completed", "completed")
                        return
                    command = parse_command(self.job["queue"].popleft().text, "job")
                    self.job["current"] = command
                    self.job["waiting"] = None if config.settings["job_dry_run"] else command.id
                    self.submit([command])

        def esp_result(self, tag, ok):
            if self.job_running() and self.job.get("waiting") == tag:
                if ok:
                    self.job["waiting"] = None
                else:
                    self.finish_job("failed", "ESP32 error; arm position is unknown")
            elif not ok:
                if self._reset_home_active:
                    self._reset_home_failed = True
                self.engine.referenced = False
                self.log("error", "ESP32 command failed; software reference is no longer trusted")

        def finish_job(self, status, message):
            phase = self.job["status"]
            self.approval.stop()
            if status != "completed":
                self.engine.stop()
                self.esp32.cancel()
                if phase == "executing" and not config.settings["job_dry_run"]:
                    self.engine.referenced = False
                    message += ". Return arm to reference and run init"
                else:
                    self.restore_real_pose()
            elif config.settings["job_dry_run"]:
                self.restore_real_pose()  # the real arm never moved
            self.script.setReadOnly(False)
            self.set_job(status, message)

        # ---------- actions ----------
        def guard(self, action):
            """Every user action goes through here so an error is logged, not fatal."""
            try:
                action()
            except CommandError as exc:
                self.log("error", str(exc))
            except Exception as exc:
                traceback.print_exc()
                self.log("error", f"{type(exc).__name__}: {exc}")

        def log(self, kind, message):
            color = {"error": "#ff7b72", "ok": "#7ee787", "esp": "#d2a8ff",
                     "cmd": "#79c0ff"}.get(kind, "#d8e1ea")
            safe = message.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            self.log_view.appendHtml(
                f'<span style="color:#667788">{time.strftime("%H:%M:%S")}</span> '
                f'<span style="color:{color}">{safe}</span>')

        def submit(self, commands):
            for command in commands:
                if not self.engine.submit(command):
                    self.log("error", f"Queue full, rejected: {command.text}")

        def run_text(self, text):
            self.require_idle()
            self.submit(parse_block(text, "ui"))

        def submit_entry(self):
            text = self.entry.text().strip()
            if text:
                self.entry.remember(text)
                self.entry.clear()
                self.run_text(text)

        def run_script(self):
            if self.job_running():
                raise CommandError("A script is already being processed")
            data = {"job_id": "manual-" + str(time.time_ns()),
                    "script": self.script.toPlainText()}
            code, answer = self.receive_script(data)
            if code != 200:
                raise CommandError(answer.get("error", "Script was rejected"))

        def servo(self, name, slider):
            self.guard(lambda: self.run_text(f"{name} {slider.value()}"))

        def on_start(self, command):
            self.log("cmd", f"[{command.source}] {command.text}")
            job = command.source == "job" and not config.settings["job_dry_run"]
            manual = self.override and command.source not in ("sim", "job") and (
                command.source == "ui" or config.settings["esp32_forward_api"])
            if command.name != "q" and (job or manual):
                self.esp32.send(config.settings["esp32_host"], command)
            if command.name == "init":
                self.scene.trail.clear()
                self.scene.draw_trail()

        def on_done(self, command):
            if command.status.startswith("error"):
                self.log("error", f"{command.text}: {command.status}")
                if self._reset_home_active:
                    self._reset_home_failed = True
                if command.source == "sim" and self.job and self.job.get("status") == "simulating":
                    self.job["simulation_error"] = command.status
            elif command.name == "q":
                QtCore.QTimer.singleShot(300, self.close)

        def stop_all(self):
            if self.job_running():
                self.finish_job("stopped", "STOPPED before completion")
                return
            if self.engine.active or self.esp32.busy:
                self.engine.referenced = False  # physical motion may continue after STOP
            if self._reset_home_active:
                self._reset_home_failed = True
                self.engine.referenced = False
            dropped = self.engine.stop()
            self.esp32.cancel()
            self.log("error", f"STOP: {dropped} command(s) cancelled")
            if self.override:
                self.log("error", "A move already sent to the ESP32 will still finish. "
                                  "Cut motor power for a real emergency.")
            self.refresh()

        def reset_arm(self):
            if self.job_running():
                raise CommandError("Cannot reset while a detection job is active; press STOP first")
            if not self.override:
                self.stop_all()
                self.engine.reset()
                self._reset_home_active = False
                self.engine.force_sequential = False
                self.clear_trail()
                self.refresh()
                self.log("ok", "Virtual arm reset to reference (hardware untouched)")
                return

            if self.engine.busy or self.esp32.busy:
                raise CommandError(
                    "Wait until Twin and ESP32 motion are completely idle before resetting. "
                    "A move already sent to the ESP32 may continue independently.")
            if not self.engine.referenced:
                raise CommandError("Twin has no valid reference. Place the arm at reference and Initialize first")

            commands = []
            for axis in ("z", "y", "x"):
                current = int(round(self.engine.step_positions[axis]))
                limits = config.step_limits[axis]
                if limits["min"] is not None and 0 < limits["min"]:
                    raise CommandError(f"Cannot return {axis.upper()} to reference 0: below minimum limit")
                if limits["max"] is not None and 0 > limits["max"]:
                    raise CommandError(f"Cannot return {axis.upper()} to reference 0: above maximum limit")
                if current:
                    effective_direction = -1 if current > 0 else 1
                    raw_direction = effective_direction * (
                        -1 if config.settings[f"invert_{axis}"] else 1)
                    delay = self.jog_delay.value() if hasattr(self, "jog_delay") else 4
                    commands.append(parse_command(
                        f"{axis} {raw_direction} {abs(current)} {delay}", "ui"))

            if not commands:
                self.log("ok", "Stepper axes are already at the reference position")
                return
            self._reset_home_active = True
            self._reset_home_failed = False
            self.engine.force_sequential = True
            self.submit(commands)
            self.log("esp", "Returning stepper axes to reference position in Z → Y → X order")

        def toggle_trail(self, visible):
            self.scene.show_trail = visible
            self.scene.draw_trail()
            self.plotter.render()

        def clear_trail(self):
            self.scene.trail.clear()
            self.scene.draw_trail()
            self.plotter.render()

        def toggle_override(self, enabled):
            if self.job_running():
                self.override_button.blockSignals(True)
                self.override_button.setChecked(self.override)
                self.override_button.blockSignals(False)
                raise CommandError("Manual Override cannot be changed during a detection job")
            if self.engine.busy or self.esp32.busy:
                self.override_button.blockSignals(True)
                self.override_button.setChecked(self.override)
                self.override_button.blockSignals(False)
                raise CommandError("Wait for all motion to finish (or press STOP) before changing Manual Override")
            # Never switch hardware routing while a queued or in-flight move exists.
            if enabled:
                self.engine.stop()
            else:
                self.esp32.cancel()
            self.override = enabled
            self.override_button.setText(f"Manual override: {'ON' if enabled else 'OFF'}")
            if enabled:
                self.log("esp", f"Manual override ON: commands typed here also go to "
                                f"{config.settings['esp32_host']}")
            else:
                self.log("ok", "Manual override OFF: simulation only")

        def set_setting(self, key, value, rebuild=False):
            def apply():
                self.require_idle()
                config.settings[key] = value
                config.save()
                if rebuild:
                    self.engine.stop()
                    self.scene.build(config.settings)
                self.refresh()
            self.guard(apply)

        # ---------- calibration ----------
        def show_calibration(self):
            key = self.cal_axis.currentData()
            self.cal_ratio.setValue(config.calibration[key])
            lines = [f"Saved ratio: {config.calibration[key]:.4f} steps per unit", ""]
            samples = config.samples[key]
            if samples:
                ratio = fit_ratio(samples)
                lines += [f"Best fit of {len(samples)} measurement(s): {ratio:.4f}", "",
                          "steps      measured   error"]
                lines += [f"{s:<10g} {m:<10g} {s / ratio - m:+.3f}" for s, m in samples]
            self.cal_info.setPlainText("\n".join(lines))

        def add_sample(self):
            self.require_idle()
            key = self.cal_axis.currentData()
            steps, measured = self.cal_steps.value(), self.cal_measured.value()
            if steps <= 0 or measured <= 0:
                raise CommandError("steps and measured movement must both be above zero")
            config.samples[key].append((steps, measured))
            config.calibration[key] = fit_ratio(config.samples[key])
            config.save()
            self.show_calibration()
            self.log("ok", f"{key} calibrated: {config.calibration[key]:.4f}")

        def save_ratio(self):
            self.require_idle()
            key = self.cal_axis.currentData()
            config.calibration[key] = self.cal_ratio.value()
            config.save()
            self.show_calibration()
            self.log("ok", f"{key} ratio saved: {config.calibration[key]:.4f}")

        def clear_samples(self):
            self.require_idle()
            config.samples[self.cal_axis.currentData()].clear()
            config.save()
            self.show_calibration()

        def show_belt(self):
            self.belt_ratio.setValue(config.settings["belt_ratio"])
            count_ = len(config.samples["belt"])
            self.belt_info.setText(f"Active ratio: {config.settings['belt_ratio']:.4f}"
                                   f"  |  measurements: {count_}")

        def apply_belt(self, ratio):
            self.require_idle()
            config.settings["belt_ratio"] = ratio
            config.save()
            self.show_belt()
            self.refresh()
            self.log("ok", f"Belt ratio set to {ratio:.4f}")

        def save_belt(self):
            self.belt_ratio.interpretText()
            self.apply_belt(self.belt_ratio.value())

        def add_belt_sample(self):
            self.require_idle()
            turned, bent = self.belt_shoulder.value(), self.belt_elbow.value()
            if turned <= 0 or bent <= 0:
                raise CommandError("both belt angles must be above zero")
            config.samples["belt"].append((bent, turned))
            self.apply_belt(fit_ratio(config.samples["belt"]))

        def clear_belt_samples(self):
            self.require_idle()
            config.samples["belt"].clear()
            config.save()
            self.show_belt()

        # ---------- server + main loop ----------
        def start_server(self):
            if args.no_server:
                self.link_label.setText("HTTP API off")
                return
            try:
                self.server = make_server(self.bridge, args.host, args.port, args.token)
            except (OSError, OverflowError) as exc:
                self.link_label.setText("HTTP API unavailable")
                self.log("error", f"Cannot open port {args.port}: {exc}. Try --port 8766")
                return
            url = f"http://{args.host}:{self.server.server_address[1]}"
            self.link_label.setText(f"● API {url}")
            self.link_label.setStyleSheet("color:#7ee787")
            self.log("ok", f"Listening. Try: {url}/cmd?c=x+1+100+4")
            if args.host not in ("127.0.0.1", "localhost") and not args.token:
                self.log("error", "API is open to your network without --token")

        def drain_inbox(self):
            for _ in range(100):  # bounded so a flood cannot freeze the UI
                try:
                    kind, payload = self.bridge.inbox.get_nowait()
                except queue.Empty:
                    return
                if kind == "commands":
                    if self.job_running():
                        for command in payload:
                            command.finish("rejected: job in progress")
                    else:
                        self.submit(payload)
                elif kind == "script":
                    payload[1].put(self.receive_script(payload[0]))
                elif kind == "esp_result":
                    self.esp_result(*payload)
                elif kind == "stop":
                    self.log("error", f"Stop requested by {payload}")
                    self.stop_all()
                elif kind == "log":
                    self.log(*payload)

        def refresh(self):
            if not hasattr(self, "approve_button"):
                return
            snapshot = self.publish()
            snapshot["steps_x"] = snapshot["steps"]["x"]
            snapshot["steps_y"] = snapshot["steps"]["y"]
            snapshot["steps_z"] = snapshot["steps"]["z"]
            for key, (label, unit) in self.values.items():
                value = snapshot[key]
                if isinstance(value, list):
                    label.setText(", ".join(f"{v:.2f}" for v in value))
                elif isinstance(value, float):
                    label.setText(f"{value:.2f}{unit}")
                else:
                    label.setText(str(value))
            self.update_step_position_label()
            z = self.engine.state.z
            self.warn_label.setText(
                "⚠ Z is beyond the drawn rail travel. Check the real limits."
                if abs(z) > 9.5 else "")
            for name, value in (("w", self.engine.state.wrist), ("c", self.engine.state.claw)):
                slider = self.sliders[name]
                if not slider.isSliderDown() and not any(
                        m.command.name == name for m in self.engine.active):
                    slider.blockSignals(True)
                    slider.setValue(int(round(min(180, max(0, value)))))
                    slider.blockSignals(False)
                    self.readouts[name].setText(f"{slider.value()}°")
            self.scene.update(self.engine.state, config.settings)
            self.plotter.render()

        def tick(self):
            try:
                self.drain_inbox()
                if self.engine.tick(time.monotonic()):
                    self.refresh()
                self.job_tick(time.monotonic())
                if self._reset_home_active and not self.engine.busy and not self.esp32.busy:
                    self._reset_home_active = False
                    self.engine.force_sequential = False
                    at_reference = all(abs(v) < 0.5 for v in self.engine.step_positions.values())
                    if at_reference and not self._reset_home_failed:
                        self.engine.referenced = True
                        self.clear_trail()
                        self.log("ok", "Stepper axes returned to reference position")
                    else:
                        self.engine.referenced = False
                        self.log("error", "Return-to-reference sequence did not complete cleanly; "
                                           "re-establish reference before continuing")
                    self._reset_home_failed = False
                    self.refresh()
                self.publish()
                self._last_error = ""
            except Exception as exc:
                if self.job_running():
                    self.finish_job("failed", "internal error")
                if self.engine.active or self.esp32.busy:
                    self.engine.referenced = False
                if self._reset_home_active:
                    self._reset_home_failed = True
                self.engine.stop()
                message = f"Motion loop error, stopped: {type(exc).__name__}: {exc}"
                if message != self._last_error:  # do not spam 60 times a second
                    self._last_error = message
                    traceback.print_exc()
                    self.log("error", message)

        def closeEvent(self, event):
            try:
                self.timer.stop()
                self.engine.stop()
                self.esp32.cancel()
                if self.server:
                    self.server.shutdown()
                    self.server.server_close()
                config.save()
                self.plotter.close()
            except Exception:
                traceback.print_exc()
            event.accept()

    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()

    def report(exc_type, exc, tb):
        traceback.print_exception(exc_type, exc, tb)
        try:
            window.log("error", f"Unexpected {exc_type.__name__}: {exc}")
        except RuntimeError:
            pass

    sys.excepthook = report
    return app, window


# =============================================================================
# 6. CLIENT, SELF-TEST, ENTRY POINT
# =============================================================================
def send_command(text: str, host: str, port: int, token: str) -> int:
    request = Request(f"http://{host}:{port}/cmd?wait=1", data=text.encode(),
                      headers={"X-Token": token} if token else {})
    try:
        with urlopen(request, timeout=130) as response:
            print(response.read().decode())
        return 0
    except HTTPError as exc:
        print(exc.read().decode(), file=sys.stderr)
    except (URLError, OSError) as exc:
        print(f"Cannot reach the twin at {host}:{port}: {exc}", file=sys.stderr)
    return 1


def selftest() -> int:
    config = Config(Path("unused.json"))
    engine = MotionEngine(config)
    engine.reset()
    clock = [0.0]

    def run(text):
        for command in parse_block(text, "test"):
            engine.submit(command)
        while engine.busy:
            clock[0] += 0.05
            engine.tick(clock[0])
        return state_snapshot(engine)

    def close(a, b):
        return np.allclose(a, b, atol=1e-3)

    L1, L2 = config.settings["upper_arm_length"], config.settings["forearm_length"]
    down = -config.settings["grip_length"]
    checks = []
    s = run("init")
    checks.append(("home: arm straight, claw down",
                   close(s["end_effector_cm"], [L1 + L2, 0, down])))
    s = run("x 1 900 4")  # 90 degrees at 10 steps/deg
    checks.append(("belt 1.0: forearm keeps its heading",
                   close(s["elbow_relative_deg"], -90)
                   and close(s["end_effector_cm"], [L2, L1, down])))
    config.settings["belt_ratio"] = 0.9
    checks.append(("belt 0.9: forearm drifts 9 degrees",
                   close(state_snapshot(engine)["forearm_absolute_deg"], 9)))
    config.settings["belt_ratio"] = 1.0
    s = run("y 1 900 4")
    checks.append(("elbow command adds to the belt angle",
                   close(s["elbow_relative_deg"], 0)
                   and close(s["end_effector_cm"], [0, L1 + L2, down])))
    checks.append(("ESP32 URL matches manual_control.py",
                   esp32_path(parse_command("x -1 100 4")) == "/move?axis=x&dir=-1&steps=100&delay=4"
                   and esp32_path(parse_command("w 90")) == "/w?angle=90"
                   and esp32_path(parse_command("init")) == "/init"))
    s = run("z 1 200 4")
    checks.append(("lead screw: 200 steps = 1 cm", close(s["z_cm"], 1)))
    s = run("w 120; c 60")
    checks.append(("servos reach target", close([s["wrist_deg"], s["claw_deg"]], [120, 60])))
    claw = dict(config.settings, claw_open=0.0, claw_closed=60.0)
    checks.append(("claw 0 = open, 60 = closed",
                   claw_gap(ArmState(claw=0), claw) > claw_gap(ArmState(claw=60), claw)))
    headings = []
    for inverted in (False, True):
        frame = forward_kinematics(ArmState(wrist=120),
                                   dict(config.settings, invert_wrist=inverted))["wrist"]
        headings.append(math.degrees(math.atan2(frame[1, 0], frame[0, 0])))
    checks.append(("invert wrist mirrors the claw rotation", close(headings, [30, -30])))
    checks.append(("fit through origin", close(fit_ratio([(100, 10), (200, 20)]), 10)))

    # Independent safety regression: inversion-aware cumulative step positions + limits.
    limit_config = Config(Path("unused_limits.json"))
    limit_config.settings["invert_x"] = True
    limit_config.step_limits["x"] = {"min": -10, "max": 10}
    limit_engine = MotionEngine(limit_config)
    limit_engine.reset()
    limit_clock = [0.0]
    def limit_run(text):
        command = parse_command(text, "test")
        limit_engine.submit(command)
        while limit_engine.busy:
            limit_clock[0] += 0.05
            limit_engine.tick(limit_clock[0])
        return command
    limit_run("init")
    moved = limit_run("x 1 5 1")
    checks.append(("inverted X tracks effective signed steps",
                   moved.status == "done" and close(limit_engine.step_positions["x"], -5)))
    rejected = limit_run("x 1 6 1")
    checks.append(("step limit rejects an inverted move beyond minimum",
                   rejected.status.startswith("error")
                   and close(limit_engine.step_positions["x"], -5)))
    try:
        check_script([parse_command("x 1 6 1", "job")], limit_engine.state,
                     limit_config.calibration, limit_config.settings,
                     limit_engine.step_positions, limit_config.step_limits)
        preflight_ok = False
    except CommandError:
        preflight_ok = True
    checks.append(("script preflight enforces cumulative step limits", preflight_ok))
    snapshot = state_snapshot(limit_engine)
    checks.append(("state endpoint exposes steps, angles, reference and limits",
                   snapshot["steps"]["x"] == -5
                   and "shoulder_exact_deg" in snapshot and "elbow_motor_deg" in snapshot
                   and "step_limits" in snapshot["model"]))

    for bad in ("", "x 2 1 1", "x 1 -5 4", "w nan", "w", "jump 3", "x 1 1.5 4"):
        try:
            parse_command(bad)
            checks.append((f"reject '{bad}'", False))
        except CommandError:
            checks.append((f"reject '{bad}'", True))
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name)
    return 0 if all(p for _, p in checks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Robotic arm digital twin")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other computers")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--token", default="", help="require this token on every request")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--send", metavar="CMD", help="send command(s) to a running twin")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.send:
        host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        return send_command(args.send, host, args.port, args.token)
    try:
        app, window = build_app(args, Config().load())
    except ImportError as exc:
        print(f"Missing package: {exc}\nRun: pip install PySide6 pyvista pyvistaqt numpy",
              file=sys.stderr)
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
