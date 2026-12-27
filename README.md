# OpenSCARA

An open-source, vision-guided SCARA robotic arm platform featuring inverse kinematics, computer vision, ESP32 control, and a real-time digital twin.

> "Science knows no country, because knowledge belongs to humanity, and is the torch which illuminates the world." — Louis Pasteur"

## What is inside

| File | Purpose |
| --- | --- |
| `robot_arm_twin_v5.py` | Real-time 3D digital twin, manual control and ESP32 link |
| `ai_solver_engine.py` | Colour detection, inverse kinematics and pick-and-place scripts |

## Quick start

```
pip install -r requirements.txt
python robot_arm_twin_v5.py
python ai_solver_engine.py
```

Run the last two in separate terminals, from the same folder.

The ESP32 runs as an access point. Connect your computer to its network; the default
address is `http://192.168.4.1`. The programs communicate over a local HTTP API.

## Before moving a real arm

1. Calibrate steps per degree, belt ratio, step limits, wrist and claw in the twin.
2. Calibrate the camera, colours, workspace and positions in the solver engine.
3. Test with **Dry run** ticked.

## Safety and disclaimer

This software moves real hardware. There are no encoders, and STOP cannot recall a move
already sent to the ESP32. Keep a power switch within reach.

The software is provided "as is", without warranty. You use it at your own risk. The author
is not responsible for damage, injury or loss, or for misuse, malicious modification or
malicious redistribution. Get the original from [https://github.com/hiteshvhitu/OpenSCARA](https://github.com/hiteshvhitu/OpenSCARA).

## Need help?

Questions about robotics or electronics are welcome, free of cost. Message me on
[LinkedIn](https://www.linkedin.com/in/hitesh-venkatesh/). Engineer to engineer, let's grow together.

## Licence and credits

[MIT License](LICENSE). Copyright (c) 2026 Hitesh Venkatesh. See
[CONTRIBUTORS.md](CONTRIBUTORS.md).

Dependencies keep their own licences: PySide6 (LGPL or commercial), PyVista and PyVistaQt
(MIT), OpenCV (Apache 2.0) and NumPy (BSD).
