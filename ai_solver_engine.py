#!/usr/bin/env python3
"""OpenSCARA - AI Detection & Motion Solver Engine  (companion to robot_arm_twin_v5.py)
Copyright (c) 2026 Hitesh Venkatesh. MIT License (see LICENSE).
SPDX-License-Identifier: MIT
Source code : https://github.com/hiteshvhitu/OpenSCARA
Developer   : https://www.linkedin.com/in/hitesh-venkatesh/
WARNING: this software moves real hardware and comes with NO WARRANTY.

    pip install PySide6 opencv-python-headless numpy pyvista pyvistaqt
    python ai_solver_engine.py              # keep robot_arm_twin_v5.py in the same folder
    python ai_solver_engine.py --selftest   # vision + solver checks, no GUI

It never talks to the ESP32. It only reads /state and posts /script to the twin.
How to use: see the bottom of this file.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

import robot_arm_twin_v5 as twin  # shared kinematics, parser, limits and theme

# =============================================================================
# GLOBALS + CONFIGURATION
# =============================================================================
HERE = Path(__file__).resolve().parent
COLOURS = ("RED", "BLUE", "GREEN")
BGR = {"RED": (60, 60, 255), "BLUE": (255, 150, 40), "GREEN": (80, 220, 80)}
STABLE_FRAMES = 8        # object must sit still this many frames before a pick
STABLE_CM = 0.4
MAX_SOLIDITY = 0.95      # above this, real (slightly ragged) objects get rejected

CAMERA_DEFAULT = {
    "source": "0", "width": 640, "height": 480,
    "length_cm": 30.0, "width_cm": 20.0, "corners": [], "corner_size": [],
    "min_area": 400, "min_solidity": 0.85,
    # Starting values only: a colour is ignored until you press "Save colour".
    # Hue min > max means the range wraps through 180 (needed for red).
    "hsv": {"RED": [170, 10, 120, 255, 70, 255], "BLUE": [95, 130, 100, 255, 50, 255],
            "GREEN": [40, 85, 80, 255, 50, 255]},
    "calibrated": [],
}
SOLVER_DEFAULT = {
    "twin_url": "http://127.0.0.1:8765", "token": "",
    "positions": {},                      # REST/RED/BLUE/GREEN -> absolute steps + angles
    "base_x": 0.0, "base_y": 0.0, "base_heading": 0.0, "base_set": False,
    "z_descent": -400, "wrist_default": 90, "delay": 4,  # claw + wrist direction: see twin
}


def load_json(name, default):
    """Returns (config, warning). Wrong or unknown entries fall back to defaults."""
    cfg = json.loads(json.dumps(default))
    path = HERE / name
    if not path.exists():
        return cfg, ""
    try:
        for key, value in json.loads(path.read_text(encoding="utf-8")).items():
            kind = type(default.get(key))
            if key in default and (isinstance(value, kind) or
                                   (kind is float and isinstance(value, int))):
                cfg[key] = value
        return cfg, ""
    except (OSError, ValueError, AttributeError) as exc:
        return cfg, f"{name} is unreadable ({exc}); using defaults"


def save_json(name, data):
    tmp = HERE / (name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(HERE / name)


# =============================================================================
# VISION: homography, colour segmentation, orientation
# =============================================================================
def homography(cam, size=None):
    """Pixel -> workspace cm. Corner order BL, BR, TR, TL; origin at BL.
    size=(w, h) of the live frame rescales corners clicked at another resolution."""
    pts = np.array(cam["corners"], np.float32)
    if pts.shape != (4, 2) or cam["length_cm"] <= 0 or cam["width_cm"] <= 0:
        raise ValueError("Workspace is not calibrated (4 corners + positive size)")
    if size and list(size) != cam["corner_size"]:
        if len(cam["corner_size"]) != 2:
            raise ValueError("Click the workspace corners again")
        sx, sy = size[0] / cam["corner_size"][0], size[1] / cam["corner_size"][1]
        if abs(sx - sy) > 0.02 * sx:
            raise ValueError("Camera picture shape changed: click the corners again")
        pts = np.float32(pts * (sx, sy))
    # In image coordinates (y down) the required order has negative signed area.
    if not cv2.isContourConvex(pts) or cv2.contourArea(pts, oriented=True) >= 0:
        raise ValueError("Corners must be clicked BL, BR, TR, TL")
    L, W = cam["length_cm"], cam["width_cm"]
    return cv2.getPerspectiveTransform(pts, np.array([[0, 0], [L, 0], [L, W], [0, W]],
                                                     np.float32))


def to_world(H, points):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2)


def colour_mask(hsv, limits):
    h0, h1, s0, s1, v0, v1 = limits
    spans = [(h0, h1)] if h0 <= h1 else [(h0, 179), (0, h1)]
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in spans:
        mask |= cv2.inRange(hsv, (lo, s0, v0), (hi, s1, v1))
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
                            cv2.MORPH_CLOSE, kernel)


def short_edge_angle(corners):
    """Direction (deg, 0..180) of the shortest edge of a 4-corner outline."""
    edges = [corners[(i + 1) % 4] - corners[i] for i in range(4)]
    # average opposite sides so perspective skew cancels
    pairs = [edges[0] - edges[2], edges[1] - edges[3]]
    short = min(pairs, key=np.linalg.norm)
    return math.degrees(math.atan2(short[1], short[0])) % 180


def detect(frame, cam, H):
    """Every candidate blob of the calibrated colours. obj["reject"] is None for usable
    objects, else the reason; usable ones come first, nearest the workspace centre."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    found = []
    for colour in cam["calibrated"]:
        contours, _ = cv2.findContours(colour_mask(hsv, cam["hsv"][colour]),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            hull = cv2.contourArea(cv2.convexHull(contour))
            if area < 0.25 * cam["min_area"] or hull <= 0:
                continue  # speckle noise, not worth reporting
            m = cv2.moments(contour)
            centre = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            box = cv2.boxPoints(cv2.minAreaRect(contour))
            obj = {"colour": colour, "contour": contour, "pixel": centre, "box": box,
                   "reject": None}
            solidity = area / hull
            if area < cam["min_area"]:
                obj["reject"] = f"too small {area:.0f}px"
            elif solidity < min(cam["min_solidity"], MAX_SOLIDITY):
                obj["reject"] = f"ragged shape {solidity:.2f}"
            if H is not None:
                world = to_world(H, [centre])[0]
                obj["world"] = (float(world[0]), float(world[1]))
                obj["angle"] = short_edge_angle(to_world(H, box))
                obj["distance"] = math.dist(world, (cam["length_cm"] / 2, cam["width_cm"] / 2))
                if not (0 <= world[0] <= cam["length_cm"] and 0 <= world[1] <= cam["width_cm"]):
                    obj["reject"] = obj["reject"] or "outside workspace"
            found.append(obj)
    return sorted(found, key=lambda o: (o["reject"] is not None, o.get("distance", 0)))


def sample_hsv(frame, x, y, radius=8):
    """HSV limits learnt from the pixels around a click on an object."""
    x, y = int(x), int(y)
    patch = frame[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    px = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    px = px[(px[:, 1] > 50) & (px[:, 2] > 40)]
    if len(px) < 40:
        raise ValueError("Click in the middle of a clearly coloured object")
    angle = np.radians(px[:, 0] * 2)  # hue is circular (red sits at both ends)
    mean = math.degrees(math.atan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2 % 180
    spread = np.percentile(np.abs((px[:, 0] - mean + 90) % 180 - 90), 95)
    half = int(min(max(spread + 6, 8), 16))
    low_s, low_v = np.percentile(px[:, 1], 5), np.percentile(px[:, 2], 5)
    return [int(round(mean - half)) % 180, int(round(mean + half)) % 180,
            max(50, int(low_s * 0.6)), 255, max(40, int(low_v * 0.5)), 255]


def hue_overlaps(cam):
    def hues(c):
        lo, hi = cam["hsv"][c][:2]
        return set(range(lo, hi + 1)) if lo <= hi else set(range(lo, 180)) | set(range(hi + 1))
    saved = cam["calibrated"]
    return [f"{a}/{b}" for i, a in enumerate(saved) for b in saved[i + 1:] if hues(a) & hues(b)]


# =============================================================================
# SOLVER: placement fit, inverse kinematics, step planning
# =============================================================================
def rot2(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def fit_placement(pairs):
    """Least-squares 2D rigid fit: workspace = R(heading) . robot + base."""
    robot, work = (np.array([p[i] for p in pairs], float) for i in (0, 1))
    if len(pairs) < 2 or np.ptp(robot, axis=0).max() < 2:
        raise ValueError("Need 2+ tip points at least 2 cm apart")
    a, b = robot - robot.mean(0), work - work.mean(0)
    heading = math.degrees(math.atan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b)))
    base = work.mean(0) - rot2(heading) @ robot.mean(0)
    error = np.linalg.norm(robot @ rot2(heading).T + base - work, axis=1).max()
    return float(base[0]), float(base[1]), heading, float(error)


def check_ready(cfg, state):
    model = state.get("model")
    if not model or "steps" not in state or "invert_wrist" not in model["settings"]:
        raise ValueError("Twin is outdated: use the updated robot_arm_twin_v5.py")
    if model["settings"]["plane"] != "horizontal":
        raise ValueError("Twin must be set to the Horizontal (SCARA) plane")
    missing = [n for n in ("REST",) + COLOURS if n not in cfg["positions"]]
    if not cfg["base_set"]:
        raise ValueError("Robot placement is not calibrated")
    if "REST" in missing:
        raise ValueError("Rest position is not calibrated")
    if not cfg["z_descent"]:
        raise ValueError("Z descent is zero")
    if not state.get("referenced"):
        raise ValueError("Twin has no reference: run init on the twin")
    if state.get("status") != "ACTIVE":
        raise ValueError(f"Twin is {state.get('status', 'unavailable')}; wait until ACTIVE")
    limits = model.get("step_limits", {})
    missing_limits = [f"{axis}.{bound}" for axis in ("x", "y", "z")
                      for bound in ("min", "max")
                      if limits.get(axis, {}).get(bound) is None]
    if missing_limits:
        raise ValueError("Configure all six Digital Twin step limits before detection: " +
                         ", ".join(missing_limits))
    return model


def inverse_kinematics(world, cfg, s):
    """Workspace point -> (x, y) in the arm frame and both (shoulder, relative elbow)."""
    L1, L2 = s["upper_arm_length"], s["forearm_length"]
    px, py = rot2(-cfg["base_heading"]) @ (np.array(world) - (cfg["base_x"], cfg["base_y"]))
    cos_q = (px * px + py * py - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    if abs(cos_q) > 1:
        raise ValueError(f"Unreachable: {math.hypot(px, py):.1f} cm from shoulder "
                         f"(reach {abs(L1 - L2):.1f} to {L1 + L2:.1f} cm)")
    q = math.degrees(math.acos(cos_q))
    solutions = []
    for rel in (q, -q):
        shoulder = math.degrees(math.atan2(py, px) - math.atan2(
            L2 * math.sin(math.radians(rel)), L1 + L2 * math.cos(math.radians(rel))))
        solutions.append(((shoulder + 180) % 360 - 180, rel))
    return px, py, solutions


def plan(obj, cfg, state):
    """Complete pick-and-place script from the twin's current state.
    obj: {"colour", "world": (x, y), "angle"}.  Returns (lines, info)."""
    model = check_ready(cfg, state)
    s, cal, colour = model["settings"], model["calibration"], obj["colour"]
    if colour not in cfg["positions"]:
        raise ValueError(f"{colour} drop position is not calibrated")
    belt = s["belt_ratio"]
    now = twin.ArmState(state["shoulder_exact_deg"], state["elbow_motor_deg"], state["z_cm"],
                        state["wrist_deg"], state["claw_deg"])
    px, py, solutions = inverse_kinematics(obj["world"], cfg, s)

    def motor_steps(axis, degrees):
        """Signed command steps that move a joint motor by `degrees`."""
        sign = 1 if degrees >= 0 else -1
        direction = -sign if s[f"invert_{axis}"] else sign
        return direction * round(abs(degrees) * cal[axis + ("+" if direction > 0 else "-")])

    def moved(axis, steps):
        """Inverse of motor_steps: degrees produced by signed steps."""
        direction = 1 if steps >= 0 else -1
        degrees = abs(steps) / cal[axis + ("+" if direction > 0 else "-")]
        return degrees * (-direction if s[f"invert_{axis}"] else direction)

    def build(shoulder, rel, order):
        lines, at = [], dict(state["steps"])

        def step(axis, delta):
            """Append raw motor-direction steps; track effective signed steps after inversion."""
            delta = int(round(delta))
            if delta:
                lines.append(f"{axis} {1 if delta > 0 else -1} {abs(delta)} {cfg['delay']}")
                at[axis] += delta * (-1 if s[f"invert_{axis}"] else 1)

        def raw_delta_to(axis, absolute_effective_target):
            effective_delta = absolute_effective_target - at[axis]
            return effective_delta * (-1 if s[f"invert_{axis}"] else 1)

        def goto(target):
            dz = raw_delta_to("z", target["z"])
            lift = dz * cfg["z_descent"] < 0  # raise before travelling, lower after
            if lift:
                step("z", dz)
            for axis in order:
                step(axis, raw_delta_to(axis, target[axis]))
            if not lift:
                step("z", dz)

        rest = cfg["positions"]["REST"]["steps"]
        step("z", raw_delta_to("z", rest["z"]))             # travel height
        nx = motor_steps("x", shoulder - now.shoulder)
        actual = now.shoulder + moved("x", nx)                # after step rounding
        ny = motor_steps("y", rel + belt * actual - now.elbow)
        for axis in order:
            step(axis, {"x": nx, "y": ny}[axis])
        actual_rel = now.elbow + moved("y", ny) - belt * actual
        # fingers close along the object's short edge (the wrist frame's local Y)
        turn = (obj["angle"] - cfg["base_heading"] - 90 - actual - actual_rel + 90) % 180 - 90
        wrist = s["wrist_neutral"] + (-turn if s["invert_wrist"] else turn)
        wrist = wrist + 180 if wrist < 0 else wrist - 180 if wrist > 180 else wrist
        wrist = round(wrist)
        lines.append(f"w {wrist}")
        lines.append(f"c {s['claw_open']:g}")
        pick = dict(at)
        step("z", cfg["z_descent"])
        lines.append(f"c {s['claw_closed']:g}")
        step("z", -cfg["z_descent"])
        goto(cfg["positions"][colour]["steps"])
        lines.append(f"c {s['claw_open']:g}")
        goto(rest)
        lines.append(f"w {cfg['wrist_default']}")
        info = {"shoulder": actual, "elbow_rel": actual_rel, "wrist": wrist, "pick_steps": pick,
                "final_steps": at, "delta_x": nx, "delta_y": ny,
                "motor_y": now.elbow + moved("y", ny)}
        return lines, info

    solutions.sort(key=lambda p: abs(p[0] - now.shoulder) + abs(p[1] + belt * p[0] - now.elbow))
    error = None
    for shoulder, rel in solutions:
        for order in ("xy", "yx"):  # the belt couples joints, so order matters for limits
            lines, info = build(shoulder, rel, order)
            try:
                twin.check_script([twin.parse_command(t) for t in lines], now, cal, s,
                              state["steps"], model.get("step_limits"))
            except twin.CommandError as exc:
                error = exc
                continue
            reached = twin.forward_kinematics(twin.ArmState(info["shoulder"], info["motor_y"]), s)
            miss = math.hypot(reached["tip"][0, 3] - px, reached["tip"][1, 3] - py)
            if miss > 0.5:
                raise ValueError(f"Step resolution/calibration gives {miss:.2f} cm error")
            info["error_cm"] = miss
            return lines, info
    raise ValueError(f"No solution within joint limits: {error}")


# =============================================================================
# SELF-TEST
# =============================================================================
def selftest():
    cam = dict(CAMERA_DEFAULT, calibrated=["RED"], length_cm=40.0, width_cm=30.0,
               corners=[[0, 300], [400, 300], [400, 0], [0, 0]])
    frame = np.zeros((300, 400, 3), np.uint8)
    box = cv2.boxPoints(((200, 150), (80, 30), 30)).astype(np.int32)
    cv2.fillPoly(frame, [box], (0, 0, 255))
    obj = detect(frame, cam, homography(cam))[0]
    checks = [("centroid", math.dist(obj["world"], (20, 15)) < 0.2),
              ("short edge angle", abs(obj["angle"] - 60) < 3)]

    engine = twin.MotionEngine(twin.Config(Path("unused.json")))
    engine.reset()
    engine.referenced = True
    state = twin.state_snapshot(engine)
    state["status"] = "ACTIVE"
    state["model"]["step_limits"] = {
        "x": {"min": -10000, "max": 10000},
        "y": {"min": -10000, "max": 10000},
        "z": {"min": -10000, "max": 10000},
    }
    zero = {"steps": {"x": 0, "y": 0, "z": 0}}
    cfg = dict(SOLVER_DEFAULT, base_x=20.0, base_y=0.0, base_heading=90.0, base_set=True,
               positions={"REST": zero, "RED": {"steps": {"x": 300, "y": 100, "z": 0}}})
    obj = {"colour": "RED", "world": (24.0, 14.0), "angle": 30.0}
    lines, info = plan(obj, cfg, state)
    for line in lines:  # replay the pick part in the twin's own motion engine
        engine.submit(twin.parse_command(line))
        if line.startswith("c "):
            break
    clock = 0.0
    while engine.busy:
        clock += 0.1
        engine.tick(clock)
    tip = twin.state_snapshot(engine)["end_effector_cm"]
    world = rot2(90) @ tip[:2] + (20, 0)
    wrist_frame = twin.forward_kinematics(engine.state, engine.config.settings)["wrist"]
    finger = 90 + math.degrees(math.atan2(wrist_frame[1, 1], wrist_frame[0, 1]))
    checks += [("claw reaches target", math.dist(world, obj["world"]) < 0.1),
               ("fingers align with short edge", abs((finger - 30 + 90) % 180 - 90) < 1),
               ("returns to rest steps", info["final_steps"] == zero["steps"])]

    # Regression: step deltas must remain correct when the physical axes are inverted.
    inverted_state = json.loads(json.dumps(state))
    inverted_state["model"]["settings"]["invert_x"] = True
    inverted_state["model"]["settings"]["invert_y"] = True
    inverted_lines, inverted_info = plan(obj, cfg, inverted_state)
    try:
        twin.check_script([twin.parse_command(line, "job") for line in inverted_lines],
                          twin.ArmState(inverted_state["shoulder_exact_deg"],
                                        inverted_state["elbow_motor_deg"],
                                        inverted_state["z_cm"], inverted_state["wrist_deg"],
                                        inverted_state["claw_deg"]),
                          inverted_state["model"]["calibration"],
                          inverted_state["model"]["settings"], inverted_state["steps"],
                          inverted_state["model"]["step_limits"])
        invert_valid = inverted_info["final_steps"] == zero["steps"]
    except twin.CommandError:
        invert_valid = False
    checks.append(("inverted motor directions preserve absolute rest/drop step targets",
                   invert_valid))
    try:
        plan(dict(obj, world=(20.0, 60.0)), cfg, state)
        checks.append(("rejects unreachable", False))
    except ValueError:
        checks.append(("rejects unreachable", True))
    half = frame[::2, ::2]
    scaled = dict(cam, corner_size=[400, 300])
    moved = detect(half, scaled, homography(scaled, (200, 150)))[0]
    checks.append(("corners rescale to a new resolution", math.dist(moved["world"], (20, 15)) < 0.4))
    far = detect(frame, dict(cam, length_cm=40.0, min_area=5000), homography(cam))[0]
    checks.append(("rejected blobs carry a reason", far["reject"].startswith("too small")))
    learnt = dict(cam, hsv=dict(cam["hsv"], RED=sample_hsv(frame, 200, 150)))
    checks.append(("colour sampled from a click detects the object",
                   detect(frame, learnt, homography(cam))[0]["reject"] is None))
    offset = json.loads(json.dumps(state))
    offset["model"]["settings"]["wrist_neutral"] = 86.0
    checks.append(("wrist alignment uses the twin's wrist neutral",
                   abs(plan(obj, cfg, offset)[1]["wrist"] - (info["wrist"] - 4)) <= 1))
    servo = json.loads(json.dumps(state))
    servo["model"]["settings"].update(claw_open=0.0, claw_closed=60.0, invert_wrist=False)
    normal, normal_info = plan(obj, cfg, servo)
    servo["model"]["settings"]["invert_wrist"] = True
    _, mirrored_info = plan(obj, cfg, servo)
    checks.append(("claw angles come from the twin",
                   [n for n in normal if n.startswith("c ")] == ["c 0", "c 60", "c 0"]))
    checks.append(("inverted wrist mirrors the servo angle",
                   abs(normal_info["wrist"] + mirrored_info["wrist"] - 180) <= 1))
    base = fit_placement([((10, 0), (20, 10)), ((0, 10), (10, 0))])
    checks.append(("placement fit", np.allclose(base[:3], (20, 0, 90), atol=1e-6)))
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in checks) else 1


# =============================================================================
# GUI
# =============================================================================
def run_gui():
    from PySide6 import QtCore, QtGui, QtWidgets as W
    Qt = QtCore.Qt

    class Camera(QtCore.QThread):
        """Grabs frames off the GUI thread and keeps only the newest one."""
        status = QtCore.Signal(str, bool)

        def __init__(self, source, width, height):
            super().__init__()
            self.source, self.size = source, (width, height)
            self.lock, self.frame, self.stamp, self.alive = threading.Lock(), None, 0.0, True

        def run(self):
            cap = None
            try:
                still = None
                if not self.source.isdigit():
                    still = cv2.imread(self.source)
                    if still is None:
                        return self.status.emit("Image file not found", False)
                else:
                    source = int(self.source)
                    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
                    cap = cv2.VideoCapture(source, backend)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                    if not cap.isOpened():
                        return self.status.emit("Camera not found", False)
                connected = False
                while self.alive:
                    ok, frame = (True, still.copy()) if still is not None else cap.read()
                    if not ok:
                        return self.status.emit("Camera disconnected", False)
                    with self.lock:
                        self.frame, self.stamp = frame, time.monotonic()
                    if not connected:
                        connected = True
                        self.status.emit(f"Connected {frame.shape[1]}x{frame.shape[0]}", True)
                    self.msleep(30)
            except Exception as exc:
                self.status.emit(f"Camera error: {exc}", False)
            finally:
                if cap:
                    cap.release()

        def latest(self):
            with self.lock:
                fresh = self.frame is not None and time.monotonic() - self.stamp < 1.0
                return self.frame.copy() if fresh else None

    class View(W.QLabel):
        """Aspect-correct video label that reports clicks in image pixels."""
        clicked = QtCore.Signal(float, float)

        def __init__(self):
            super().__init__("No camera")
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setMinimumSize(480, 360)
            self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Ignored)
            self.setStyleSheet("background:#0b0f14; border:1px solid #2b3846; border-radius:8px;")
            self.image_size = (1, 1)

        def show_frame(self, frame):
            h, w = frame.shape[:2]
            self.image_size = (w, h)
            image = QtGui.QImage(frame.data, w, h, frame.strides[0],
                                 QtGui.QImage.Format.Format_BGR888)
            self.setPixmap(QtGui.QPixmap.fromImage(image).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

        def mousePressEvent(self, event):
            pix = self.pixmap()
            if pix is None or pix.isNull():
                return
            x = (event.position().x() - (self.width() - pix.width()) / 2) / pix.width()
            y = (event.position().y() - (self.height() - pix.height()) / 2) / pix.height()
            if 0 <= x <= 1 and 0 <= y <= 1:
                self.clicked.emit(x * self.image_size[0], y * self.image_size[1])

    class Window(W.QMainWindow):
        replied = QtCore.Signal(object, object, object)  # callback, data, error

        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"{twin.PROJECT} - AI Detection & Motion Solver Engine")
            twin.add_about_menu(self)
            self.resize(1360, 850)
            self.cam, warn_a = load_json("camera_config.json", CAMERA_DEFAULT)
            self.cfg, warn_b = load_json("solver_config.json", SOLVER_DEFAULT)
            self.camera, self.state, self.polling, self.lost = None, None, False, 0
            self.running, self.phase, self.job, self.accepted = False, "idle", None, None
            self.clicking, self.clicks, self.pairs, self.tip = None, [], [], None
            self.track, self.ignored, self.settle_until = None, [], 0.0
            self.map_error, self.banner, self.solved = "", "", None
            self.replied.connect(self.on_reply)
            self.build_ui()
            for warning in filter(None, (warn_a, warn_b)):
                self.log(warning, "#ff7b72")
            self.check_config()
            self.timers = []
            for interval, slot in ((66, self.on_frame), (400, self.poll)):
                timer = QtCore.QTimer(self)
                timer.timeout.connect(lambda f=slot: self.guard(f))
                timer.start(interval)
                self.timers.append(timer)
            self.guard(self.connect_camera)

        # ---------- small helpers ----------
        def guard(self, action):
            try:
                action()
            except Exception as exc:
                self.log(str(exc) or type(exc).__name__, "#ff7b72")

        def log(self, text, colour="#d8e1ea"):
            safe = text.replace("&", "&amp;").replace("<", "&lt;")
            self.console.appendHtml(f'<span style="color:#667788">{time.strftime("%H:%M:%S")}'
                                    f'</span> <span style="color:{colour}">{safe}</span>')

        def button(self, text, slot, name=""):
            b = W.QPushButton(text)
            b.setObjectName(name)
            b.clicked.connect(lambda _=False: self.guard(slot))
            return b

        def spin(self, store, key, lo, hi, save, decimals=0):
            box = W.QDoubleSpinBox() if decimals else W.QSpinBox()
            box.setRange(lo, hi)
            box.setValue(store[key])
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda v: self.guard(lambda: (store.__setitem__(key, v),
                                                                   save())))
            return box

        def check_config(self):
            """Flag saved settings that silently break detection."""
            if self.cam["min_solidity"] > MAX_SOLIDITY:
                self.log(f"Min solidity {self.cam['min_solidity']:.2f} rejects real objects; "
                         "reset to 0.85", "#ff9f68")
                self.cam["min_solidity"] = 0.85
                self.save_cam()
            self.check_shape()
            if hue_overlaps(self.cam):
                self.log(f"Hue ranges overlap: {', '.join(hue_overlaps(self.cam))}. Re-sample "
                         "those colours", "#ff9f68")

        def check_shape(self):
            """Warn when length and width look swapped compared with the clicked corners."""
            if len(self.cam["corners"]) != 4:
                return
            bl, br, _, tl = np.array(self.cam["corners"], float)
            seen = np.linalg.norm(br - bl) / max(np.linalg.norm(tl - bl), 1)
            typed = self.cam["length_cm"] / self.cam["width_cm"]
            if (seen - 1) * (typed - 1) < 0 and abs(seen / typed - 1) > 0.3:
                self.log(f"Length X / Width Y look swapped: edge BL-BR looks "
                         f"{'longer' if seen > 1 else 'shorter'} than BL-TL", "#ff9f68")

        def apply_size(self):
            length, width = self.workspace_size()
            if (length, width) == (self.cam["length_cm"], self.cam["width_cm"]):
                return
            self.cam.update(length_cm=length, width_cm=width)
            self.save_cam()
            self.ignored, self.pairs = [], []
            self.log(f"Workspace is now {length} x {width} cm; check the robot placement",
                     "#ffd166")
            self.check_shape()

        def edge_preset(self):
            """Shoulder at the middle of edge BL-BR, arm pointing into the workspace."""
            length, _ = self.workspace_size()
            for box, value in zip(self.base_boxes, (length / 2, 0.0, 90.0)):
                box.setValue(value)
            self.accept_base()
            self.log("Placement: shoulder at middle of BL-BR, heading 90 deg", "#7ee787")

        def save_cam(self):
            save_json("camera_config.json", self.cam)

        def save_cfg(self):
            save_json("solver_config.json", self.cfg)

        def group(self, layout, title):
            box = W.QGroupBox(title)
            form = W.QFormLayout(box)
            layout.addWidget(box)
            return form

        def row(self, *widgets):
            box = W.QHBoxLayout()
            for widget in widgets:
                box.addWidget(widget)
            return box

        # ---------- layout ----------
        def build_ui(self):
            central = W.QWidget()
            self.setCentralWidget(central)
            root = W.QVBoxLayout(central)
            self.link = W.QLabel("Twin: connecting...")
            self.cam_status = W.QLabel("Camera: -")
            head = self.row(self.cam_status, self.link)
            head.insertStretch(1, 1)
            root.addLayout(head)
            self.tabs = W.QTabWidget()
            self.cal_view, self.det_view = View(), View()
            self.cal_view.clicked.connect(lambda x, y: self.guard(lambda: self.on_click(x, y)))
            self.console = W.QPlainTextEdit()
            self.console.setReadOnly(True)
            self.console.setMaximumBlockCount(500)
            self.console.setFixedHeight(120)
            for title, view, panel in (("Calibration", self.cal_view, self.calibration_panel()),
                                       ("Detection && Solver", self.det_view,
                                        self.detection_panel())):
                split = W.QSplitter()
                split.addWidget(view)
                split.addWidget(panel)
                split.setStretchFactor(0, 1)
                split.setSizes([900, 440])
                self.tabs.addTab(split, title)
            root.addWidget(self.tabs, 1)
            root.addWidget(self.console)
            tip = W.QLabel("How to use:  1 Camera  2 Colours  3 Workspace corners  4 Robot "
                           "placement  5 Rest + drop positions  6 Run init on the twin  "
                           "7 Detection tab → Start  8 Approve on the twin")
            tip.setStyleSheet("color:#6cc4ff; padding:4px;")
            tip.setWordWrap(True)
            root.addWidget(tip)

        def calibration_panel(self):
            page = W.QWidget()
            layout = W.QVBoxLayout(page)
            cam, cfg = self.cam, self.cfg

            form = self.group(layout, "1. Camera")
            self.source = W.QComboBox()
            self.source.setEditable(True)
            self.source.addItems([str(i) for i in range(5)])
            self.source.setCurrentText(cam["source"])
            self.resolution = W.QComboBox()
            self.resolution.addItems(["640x480", "800x600", "1280x720", "1920x1080"])
            self.resolution.setEditable(True)
            self.resolution.setCurrentText(f"{cam['width']}x{cam['height']}")
            form.addRow("Index / file", self.source)
            form.addRow("Resolution", self.resolution)
            form.addRow(self.button("Connect camera", self.connect_camera, "primary"))

            form = self.group(layout, "2. Colour (HSV)")
            self.colour = W.QComboBox()
            self.colour.addItems(COLOURS)
            form.addRow("Colour", self.colour)
            self.sliders = []
            for i, name in enumerate(("Hue min", "Hue max", "Sat min", "Sat max",
                                      "Val min", "Val max")):
                slider = W.QSlider(Qt.Orientation.Horizontal)
                slider.setRange(0, 179 if i < 2 else 255)
                number = W.QLabel()
                number.setMinimumWidth(30)
                slider.valueChanged.connect(lambda v, n=number: n.setText(str(v)))
                form.addRow(name, self.row(slider, number))
                self.sliders.append(slider)
            self.colour.currentTextChanged.connect(self.load_sliders)
            self.load_sliders("RED")
            self.show_mask = W.QCheckBox("Show mask preview")
            form.addRow(self.show_mask)
            form.addRow(self.button("Pick colour by clicking the object", self.start_sample,
                                    "primary"))
            form.addRow("Min area (px)", self.spin(cam, "min_area", 10, 10 ** 6, self.save_cam))
            solidity = self.spin(cam, "min_solidity", 0, MAX_SOLIDITY, self.save_cam, 2)
            solidity.setSingleStep(0.05)
            form.addRow("Min solidity", solidity)
            form.addRow(self.button("Save colour", self.save_colour, "primary"))

            form = self.group(layout, "3. Workspace")
            self.length = W.QLineEdit(str(cam["length_cm"]))
            self.width_ = W.QLineEdit(str(cam["width_cm"]))
            form.addRow("Length X (cm)", self.length)
            form.addRow("Width Y (cm)", self.width_)
            for box in (self.length, self.width_):
                box.editingFinished.connect(lambda: self.guard(self.apply_size))
            form.addRow(self.button("Select 4 corners (BL, BR, TR, TL)", self.start_corners,
                                    "primary"))

            form = self.group(layout, "4. Robot placement in the workspace")
            note = W.QLabel("Type where the shoulder is, OR lower the claw to the table, press "
                            "'Teach point' and click its tip. Repeat 2+ times.")
            note.setWordWrap(True)
            form.addRow(note)
            self.base_boxes = []
            for key, title in (("base_x", "Shoulder X (cm)"), ("base_y", "Shoulder Y (cm)"),
                               ("base_heading", "Arm zero heading (°)")):
                box = self.spin(cfg, key, -1000, 1000, self.save_cfg, 2)
                form.addRow(title, box)
                self.base_boxes.append(box)
            form.addRow(self.row(self.button("Use typed values", self.accept_base),
                                 self.button("Teach point", self.teach_point, "primary"),
                                 self.button("Clear", self.clear_points)))
            form.addRow(self.button("Shoulder at middle of BL-BR edge", self.edge_preset))
            self.base_label = W.QLabel("Set" if cfg["base_set"] else "NOT SET")
            form.addRow("Status", self.base_label)

            form = self.group(layout, "5. Positions (absolute steps from twin)")
            for name in ("REST",) + COLOURS:
                form.addRow(self.button(f"Save current position as {name}",
                                        lambda n=name: self.save_position(n)))
            self.positions = W.QLabel()
            form.addRow(self.positions)
            self.show_positions()

            form = self.group(layout, "6. Z and wrist rest angle")
            form.addRow("Z descent steps (sign = down)",
                        self.spin(cfg, "z_descent", -10 ** 6, 10 ** 6, self.save_cfg))
            form.addRow("Wrist default (°)",
                        self.spin(cfg, "wrist_default", 0, 180, self.save_cfg))
            note = W.QLabel("Claw open/closed angles and wrist direction are set in the "
                            "Digital Twin: Calibration tab, Wrist and claw servos.")
            note.setWordWrap(True)
            form.addRow(note)

            form = self.group(layout, "Configuration")
            form.addRow(self.row(self.button("Save all", self.save_all),
                                 self.button("Reload from disk", self.reload)))
            area = W.QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            area.setMinimumWidth(430)
            return area

        def detection_panel(self):
            page = W.QWidget()
            page.setMinimumWidth(430)
            layout = W.QVBoxLayout(page)
            self.start_button = self.button("Start detection", self.toggle_run, "primary")
            layout.addWidget(self.start_button)
            form = self.group(layout, "Ready to start?")
            self.ready_label = W.QLabel("-")
            self.ready_label.setWordWrap(True)
            form.addRow(self.ready_label)
            form = self.group(layout, "Digital Twin")
            self.url = W.QLineEdit(self.cfg["twin_url"])
            self.token = W.QLineEdit(self.cfg["token"])
            self.token.setEchoMode(W.QLineEdit.EchoMode.Password)
            for key, box in (("twin_url", self.url), ("token", self.token)):
                box.editingFinished.connect(lambda k=key, b=box: self.guard(
                    lambda: (self.cfg.__setitem__(k, b.text().strip()), self.save_cfg())))
            form.addRow("URL", self.url)
            form.addRow("Token", self.token)
            form.addRow("Motor delay (ms)", self.spin(self.cfg, "delay", 0, 10000, self.save_cfg))
            form = self.group(layout, "Status")
            self.values = {}
            for key, title in (("engine", "Engine"), ("twin", "Twin state"),
                               ("object", "Detected (cm)"), ("orient", "Short-edge angle"),
                               ("steps", "Actual steps X / Y / Z"), ("angles", "Actual angles"),
                               ("target", "Target angles"), ("delta", "Pick Δ steps X / Y"),
                               ("pick", "Pick position steps")):
                self.values[key] = W.QLabel("-")
                self.values[key].setStyleSheet("color:#ffd166; font-family:Consolas,monospace;")
                self.values[key].setWordWrap(True)
                form.addRow(title, self.values[key])
            layout.addWidget(W.QLabel("Solver script (preview until a job is sent)"))
            self.preview = W.QPlainTextEdit()
            self.preview.setReadOnly(True)
            self.preview.setMinimumHeight(140)
            layout.addWidget(self.preview, 1)
            area = W.QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            area.setMinimumWidth(450)
            return area

        # ---------- camera + calibration ----------
        def connect_camera(self):
            width, height = (int(v) for v in self.resolution.currentText().lower().split("x"))
            self.cam.update(source=self.source.currentText().strip(), width=width, height=height)
            self.save_cam()
            self.stop_camera()
            self.camera = Camera(self.cam["source"], width, height)
            self.camera.status.connect(self.camera_status)
            self.camera.start()

        def camera_status(self, text, ok):
            self.cam_status.setText(f"Camera: {text}")
            self.cam_status.setStyleSheet(f"color:{'#7ee787' if ok else '#ff7b72'};")
            self.log(f"Camera: {text}", "#7ee787" if ok else "#ff7b72")

        def stop_camera(self):
            if self.camera:
                self.camera.alive = False
                self.camera.wait(3000)
                self.camera = None

        def load_sliders(self, colour):
            for slider, value in zip(self.sliders, self.cam["hsv"][colour]):
                slider.setValue(value)

        def save_colour(self):
            colour = self.colour.currentText()
            values = [s.value() for s in self.sliders]
            if values[2] > values[3] or values[4] > values[5]:
                raise ValueError("Saturation and Value minimums must not exceed their maximums")
            self.cam["hsv"][colour] = values
            if colour not in self.cam["calibrated"]:
                self.cam["calibrated"].append(colour)
            self.save_cam()
            self.ignored = []
            self.log(f"{colour} saved", "#7ee787")
            if hue_overlaps(self.cam):
                self.log(f"Warning, hue ranges overlap: {', '.join(hue_overlaps(self.cam))}",
                         "#ff9f68")

        def start_sample(self):
            self.show_mask.setChecked(False)
            self.clicking = "sample"
            self.log(f"Click the middle of the {self.colour.currentText()} object", "#ffd166")

        def workspace_size(self):
            length, width = float(self.length.text()), float(self.width_.text())
            if not (0 < length < 1e4 and 0 < width < 1e4):
                raise ValueError("Workspace length and width must be positive numbers")
            return length, width

        def start_corners(self):
            self.workspace_size()
            self.clicking, self.clicks = "corners", []
            self.log("Click the BOTTOM-LEFT corner", "#ffd166")

        def teach_point(self):
            homography(self.cam)
            if not self.state or not self.state.get("referenced"):
                raise ValueError("Twin must be connected and initialised")
            if self.state.get("status") != "ACTIVE":
                raise ValueError("Twin must be ACTIVE and idle before teaching placement points")
            self.tip = self.state["end_effector_cm"][:2]
            self.clicking = "tip"
            self.log("Click the claw tip in the preview", "#ffd166")

        def on_click(self, x, y):
            if self.clicking == "sample":
                frame = self.camera.latest() if self.camera else None
                if frame is None:
                    raise ValueError("No camera picture")
                values = sample_hsv(frame, x, y)
                for slider, value in zip(self.sliders, values):
                    slider.setValue(value)
                self.clicking = None
                self.save_colour()
            elif self.clicking == "corners":
                self.clicks.append([x, y])
                names = ("BOTTOM-LEFT", "BOTTOM-RIGHT", "TOP-RIGHT", "TOP-LEFT")
                if len(self.clicks) < 4:
                    return self.log(f"Now click {names[len(self.clicks)]}", "#ffd166")
                length, width = self.workspace_size()
                new = dict(self.cam, corners=self.clicks, length_cm=length, width_cm=width,
                           corner_size=list(self.cal_view.image_size))
                self.clicking = None
                homography(new)  # raises if the order is wrong
                self.cam.update(new)
                self.save_cam()
                self.ignored = []
                self.log("Workspace calibrated", "#7ee787")
                self.check_shape()
            elif self.clicking == "tip":
                point = to_world(homography(self.cam, self.cal_view.image_size), [(x, y)])[0]
                self.pairs.append((self.tip, point))
                self.clicking = None
                if len(self.pairs) < 2:
                    return self.log("Point 1 stored. Move the arm and teach another", "#ffd166")
                bx, by, heading, error = fit_placement(self.pairs)
                for box, value in zip(self.base_boxes, (bx, by, heading)):
                    box.setValue(value)
                self.accept_base()
                self.log(f"Placement fitted, worst error {error:.2f} cm",
                         "#7ee787" if error < 0.7 else "#ff9f68")

        def accept_base(self):
            for box in self.base_boxes:
                box.interpretText()
            self.cfg["base_set"] = True
            self.ignored = []
            self.base_label.setText("Set")
            self.save_cfg()

        def clear_points(self):
            self.pairs, self.clicking = [], None

        def save_position(self, name):
            def store(state, error):
                if error:
                    return self.log(f"Cannot read twin: {error}", "#ff7b72")
                if not state.get("referenced") or state.get("status") != "ACTIVE":
                    return self.log("Twin must be initialised, ACTIVE and idle", "#ff7b72")
                self.cfg["positions"][name] = {
                    "steps": state["steps"], "shoulder_deg": state["shoulder_deg"],
                    "elbow_deg": state["elbow_relative_deg"]}
                self.save_cfg()
                self.show_positions()
                self.log(f"{name} saved: {state['steps']}", "#7ee787")
            self.request("/state", store)

        def show_positions(self):
            lines = []
            for name in ("REST",) + COLOURS:
                p = self.cfg["positions"].get(name)
                s = p["steps"] if p else None
                lines.append(f"{name:6} X {s['x']}  Y {s['y']}  Z {s['z']}" if s
                             else f"{name:6} not set")
            self.positions.setText("\n".join(lines))

        def save_all(self):
            self.save_cam()
            self.save_cfg()
            self.log("Configuration saved", "#7ee787")

        def reload(self):
            if self.running:
                raise ValueError("Stop detection first")
            for name, store, default in (("camera_config.json", self.cam, CAMERA_DEFAULT),
                                         ("solver_config.json", self.cfg, SOLVER_DEFAULT)):
                data, warning = load_json(name, default)
                store.clear()
                store.update(data)
                if warning:
                    self.log(warning, "#ff7b72")
            index = self.tabs.currentIndex()
            self.stop_camera()
            old = self.takeCentralWidget()
            old.deleteLater()
            history = self.console.toPlainText()
            self.build_ui()
            self.console.setPlainText(history)
            self.check_config()
            self.tabs.setCurrentIndex(index)
            self.connect_camera()

        # ---------- communication ----------
        def request(self, path, callback, body=None):
            """HTTP on a worker thread; callback(data, error) runs on the GUI thread."""
            url = self.cfg["twin_url"].rstrip("/") + path
            headers = {"X-Token": self.cfg["token"]} if self.cfg["token"] else {}

            def work():
                data, error = None, None
                try:
                    payload = json.dumps(body).encode() if body else None
                    with urlopen(Request(url, data=payload, headers=headers), timeout=6) as r:
                        data = json.loads(r.read())
                except HTTPError as exc:
                    error = f"HTTP {exc.code} {exc.read().decode(errors='replace')}"
                except Exception as exc:
                    error = str(exc)
                try:
                    self.replied.emit(callback, data, error)
                except RuntimeError:
                    pass  # window already closed
            threading.Thread(target=work, daemon=True).start()

        def on_reply(self, callback, data, error):
            self.guard(lambda: callback(data, error))

        def poll(self):
            if not self.polling:
                self.polling = True
                sent_at = time.monotonic()
                self.request("/state", lambda s, e: self.on_state(s, e, sent_at))

        def on_state(self, state, error, sent_at):
            self.polling = False
            if error or "status" not in state:
                self.lost += 1
                self.state = None
                self.link.setText("Twin: NOT CONNECTED" if error else "Twin: OUTDATED VERSION")
                self.link.setStyleSheet("color:#ff7b72;")
                self.values["twin"].setText("DEACTIVE")
                if self.job and self.lost > 10:
                    self.halt("Lost the twin during a job; outcome unknown")
                return
            self.lost, self.state = 0, state
            colour = {"ACTIVE": "#7ee787", "BUSY": "#ffb055"}.get(state["status"], "#ff7b72")
            self.link.setText(f"Twin: {state['status']}")
            self.link.setStyleSheet(f"color:{colour}; font-weight:bold;")
            job = state.get("job") or {}
            self.values["twin"].setText(f"{state['status']}  {job.get('message', '')}")
            st = state["steps"]
            self.values["steps"].setText(f"{st['x']} / {st['y']} / {st['z']}")
            self.values["angles"].setText(f"shoulder {state['shoulder_deg']:.2f}°, elbow "
                                          f"{state['elbow_relative_deg']:.2f}°")
            # ignore replies to polls made before the twin accepted the job
            if self.job and self.accepted and sent_at > self.accepted:
                if job.get("id") != self.job:
                    self.halt("Twin lost the job (restarted?)")
                elif job["status"] == "completed":
                    self.job, self.accepted, self.track = None, None, None
                    self.settle_until = time.monotonic() + 1.5
                    self.log("Job completed", "#7ee787")
                elif job["status"] in ("failed", "stopped"):
                    self.halt(f"Job {job['status']}: {job['message']}")

        # ---------- detection cycle ----------
        def toggle_run(self):
            if self.running:
                self.running = False
                self.log("Detection stopped. A job already sent continues; use STOP on the twin")
            else:
                self.validate_setup()
                self.running, self.ignored, self.track = True, [], None
                if self.phase == "error":
                    self.job, self.accepted, self.phase = None, None, "idle"
                self.log("Detection started", "#7ee787")
            self.start_button.setText("Stop detection" if self.running else "Start detection")

        def readiness(self):
            """(ok, text, blocks_start) for everything a pick needs."""
            cam, cfg, state = self.cam, self.cfg, self.state or {}
            model = state.get("model") or {}
            limits = model.get("step_limits", {})
            missing = [c for c in COLOURS if c not in cam["calibrated"]]
            rows = [
                (not self.map_error, self.map_error or "Workspace mapped", True),
                (not missing, f"Colours not saved: {', '.join(missing)}" if missing
                 else "Colours saved", True),
                (cfg["base_set"], "Robot placement", True),
                ("REST" in cfg["positions"], "REST position saved", True)]
            rows += [(c in cfg["positions"], f"{c} drop position saved", False) for c in COLOURS]
            rows += [
                (bool(model), "Digital Twin connected", True),
                (bool(state.get("referenced")), "Twin initialised (press Initialize)", True),
                (model.get("settings", {}).get("plane") == "horizontal",
                 "Twin plane is Horizontal", True),
                (all(limits.get(a, {}).get(e) is not None
                     for a in "xyz" for e in ("min", "max")), "All six step limits set", True),
                (bool(cfg["z_descent"]), "Z descent set", True)]
            return rows

        def validate_setup(self):
            blocked = [text for ok, text, blocks in self.readiness() if blocks and not ok]
            if blocked:
                raise ValueError("Cannot start. Missing: " + "; ".join(blocked))
            check_ready(self.cfg, self.state)

        def halt(self, reason):
            self.running, self.job, self.accepted, self.phase = False, None, None, "error"
            self.start_button.setText("Start detection")
            self.log(f"ERROR: {reason}", "#ff7b72")

        def on_frame(self):
            frame = self.camera.latest() if self.camera else None
            if frame is None:
                self.track = None
                return
            size = frame.shape[1::-1]
            try:
                H, self.map_error = homography(self.cam, size), ""
            except (ValueError, cv2.error) as exc:
                H, self.map_error = None, str(exc)
            calibrating = self.tabs.currentIndex() == 0
            shown = self.cam
            if calibrating:  # preview the live slider values for the chosen colour
                colour = self.colour.currentText()
                values = [s.value() for s in self.sliders]
                shown = dict(self.cam, calibrated=[colour],
                             hsv=dict(self.cam["hsv"], **{colour: values}))
                if self.show_mask.isChecked():
                    mask = colour_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), values)
                    return self.cal_view.show_frame(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
            objects = detect(frame, shown, H)
            if not calibrating:
                self.cycle(objects, H)
            self.draw(frame, objects, H, calibrating)
            (self.cal_view if calibrating else self.det_view).show_frame(frame)

        def skip_reason(self, obj):
            return next((why for point, why in self.ignored
                         if "world" in obj and math.dist(obj["world"], point) < 1.0), None)

        def draw(self, frame, objects, H, calibrating):
            scale = max(0.5, frame.shape[1] / 1800)
            thick = 1 if scale < 0.8 else 2

            def text(label, at, colour):
                at = (int(at[0]), int(at[1]))
                (w, h), base = cv2.getTextSize(label, 0, scale, thick)
                cv2.rectangle(frame, (at[0] - 3, at[1] - h - 3), (at[0] + w + 3, at[1] + base),
                              (20, 15, 11), -1)
                cv2.putText(frame, label, at, 0, scale, colour, thick, cv2.LINE_AA)

            corners = self.clicks if self.clicking == "corners" else self.cam["corners"]
            if corners and (H is not None or self.clicking):
                pts = np.float32(corners)
                if self.clicking != "corners" and list(frame.shape[1::-1]) != self.cam["corner_size"]:
                    pts *= np.float32(frame.shape[1::-1]) / self.cam["corner_size"]
                pts = np.int32(pts)
                cv2.polylines(frame, [pts], len(pts) == 4, (255, 200, 80), 2)
                for name, p in zip(("BL (0,0)", "BR  +X", "TR", "TL  +Y"), pts):
                    cv2.circle(frame, tuple(p.tolist()), 5, (0, 255, 255), -1)
                    text(name, p + (6, -6), (0, 255, 255))
            first = True
            for obj in objects:
                reason = obj["reject"]
                if reason and not calibrating and reason.startswith("too small"):
                    continue
                reason = reason or (None if calibrating else self.skip_reason(obj))
                colour = (150, 150, 150) if reason else BGR[obj["colour"]]
                centre = tuple(int(v) for v in obj["pixel"])
                cv2.drawContours(frame, [obj["contour"]], 0, colour, 1)
                cv2.drawContours(frame, [obj["box"].astype(np.int32)], 0, colour, 2)
                cv2.drawMarker(frame, centre, (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
                label = obj["colour"]
                if "world" in obj:
                    label += f" X{obj['world'][0]:.1f} Y{obj['world'][1]:.1f} A{obj['angle']:.0f}"
                text(label, (centre[0] + 10, centre[1] - 10), colour)
                if reason:
                    text(reason[:60], (centre[0] + 10, centre[1] + 30 * scale), (80, 170, 255))
                elif first and not calibrating:
                    cv2.circle(frame, centre, 18, (0, 255, 255), 2)
                    first = False
            banner = self.map_error if calibrating else self.banner
            if banner:
                text(banner[:90], (12, 36 * scale), (80, 200, 255))

        def preview_solver(self, best):
            """Run the solver on the best object so problems show before (and without) Start."""
            key = (best["colour"], round(best["world"][0]), round(best["world"][1]),
                   json.dumps([self.cfg] + [(self.state or {}).get(k) for k in
                                            ("steps", "model", "referenced", "status")],
                              sort_keys=True))
            if self.solved and self.solved[0] == key:
                return self.solved[1]
            message = ""
            try:
                if not self.state:
                    raise ValueError("Digital Twin is not connected")
                lines, info = plan(best, self.cfg, self.state)
                self.show_solution(lines, info)
            except (ValueError, KeyError) as exc:
                message = str(exc)
                self.preview.setPlainText(f"No script: {message}")
                for name in ("target", "delta", "pick"):
                    self.values[name].setText("-")
            self.solved = (key, message)
            return message

        def show_solution(self, lines, info):
            self.preview.setPlainText("\n".join(lines))
            self.values["target"].setText(
                f"shoulder {info['shoulder']:.2f}°, elbow {info['elbow_rel']:.2f}°, "
                f"wrist {info['wrist']}°")
            self.values["delta"].setText(f"{info['delta_x']:+d} / {info['delta_y']:+d}")
            p = info["pick_steps"]
            self.values["pick"].setText(f"{p['x']} / {p['y']} / {p['z']}")

        def cycle(self, objects, H):
            valid = [o for o in objects if "world" in o and not o["reject"]]
            usable = [o for o in valid if not self.skip_reason(o)]
            best = usable[0] if usable else None
            if best:
                self.values["object"].setText(
                    f"{best['colour']}  X {best['world'][0]:.2f}  Y {best['world'][1]:.2f}")
                self.values["orient"].setText(f"{best['angle']:.1f}°")
            else:
                self.values["object"].setText("nothing")
                self.values["orient"].setText("-")
            rows = self.readiness()
            self.ready_label.setText("<br>".join(
                f'<span style="color:{"#7ee787" if ok else "#ff7b72" if blocks else "#ffb055"}">'
                f'{"&#10003;" if ok else "&#10007;"} {label}</span>'
                for ok, label, blocks in rows))
            status = (self.state or {}).get("status", "DEACTIVE")
            problem = self.preview_solver(best) if best and not self.job else ""
            blocked = next((label for ok, label, blocks in rows if blocks and not ok), None)
            if self.job:
                text = "waiting for the twin (approve there)"
            elif blocked:
                text = f"not ready: {blocked}"
            elif not self.running:
                text = "error, press Start" if self.phase == "error" else "press Start detection"
            elif status != "ACTIVE":
                text = f"waiting: twin is {status}"
            elif not best:
                text = "looking for an object" if not valid else "all visible objects were skipped"
            else:
                text = "holding still check"
            if problem and not blocked:
                text = problem
            self.values["engine"].setText(text)
            self.banner = text.replace("°", " deg")
            if (not self.running or self.job or status != "ACTIVE" or not best
                    or H is None or time.monotonic() < self.settle_until):
                self.track = None
                return
            if self.track and self.track[0] == best["colour"] and \
                    math.dist(self.track[1], best["world"]) < STABLE_CM:
                self.track[2] += 1
            else:
                self.track = [best["colour"], best["world"], 1]
            if self.track[2] >= STABLE_FRAMES:
                self.track = None
                self.job = uuid.uuid4().hex  # claimed: no second operation can start
                self.request("/state", lambda s, e, o=best, j=self.job: self.solve(o, j, s, e))

        def solve(self, obj, job_id, state, error):
            """Second half of a cycle, using a state read just now."""
            if job_id != self.job:
                return
            if error or state.get("status") != "ACTIVE" or not self.running:
                self.job = None
                return
            try:
                lines, info = plan(obj, self.cfg, state)
            except (ValueError, KeyError) as exc:
                self.job = None
                self.ignored.append((obj["world"], str(exc)))
                return self.log(f"{obj['colour']} skipped: {exc}", "#ff9f68")
            self.show_solution(lines, info)

            def sent(data, problem):
                if job_id != self.job:
                    return
                if problem and problem.startswith("HTTP"):
                    self.halt(f"Twin rejected the script: {problem}")
                else:  # on a lost reply, /state shows whether the job exists
                    self.accepted = time.monotonic()
                    self.log(f"{obj['colour']} job sent", "#79c0ff")
            self.request("/script", sent, {"job_id": job_id, "script": "\n".join(lines)})

        def closeEvent(self, event):
            for timer in self.timers:
                timer.stop()
            self.stop_camera()
            event.accept()

    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(twin.STYLE)
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else run_gui())

# =============================================================================
# HOW TO USE
# 1. Start robot_arm_twin_v5.py, then this file. In the twin, put the real arm in its
#    reference pose and press Initialize. Set joint limits in Setup.
# 2. Calibration tab: connect camera -> save each colour -> enter workspace size and
#    click corners BL, BR, TR, TL -> set the robot placement.
# 3. Jog the twin (Manual override ON to move the real arm too) and save REST
#    (outside the camera view, raised), RED, BLUE and GREEN positions.
# 4. Detection tab -> Start. The twin simulates each job; press Approve there
#    (or tick Auto Approve). "Dry run" in twin Setup is ON until you untick it.
# =============================================================================
