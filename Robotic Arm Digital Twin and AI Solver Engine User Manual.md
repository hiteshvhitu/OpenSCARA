# Robotic Arm Digital Twin and AI Solver Engine User Manual

Dec 25, 2026 · @Hitesh

## 1. Overview and safety

The system sorts coloured objects with the robotic arm, using two programs that run side by side.

1. The **AI Solver Engine** (`ai_solver_engine.py`) sees the object through the camera and calculates the motor steps.
2. It sends a script to the **Digital Twin** (`robot_arm_twin_v5.py`), which simulates it.
3. You approve the simulation.
4. The Twin sends the commands to the ESP32, which moves the arm. In Dry run, nothing is sent.

The engine never talks to the ESP32 directly.

### Safety rules

- **The arm has no encoders.** The software assumes every step happens. Missed steps or a bumped arm make its position wrong.
- **Press Initialize only when the real arm is in its reference pose.** Use the same pose every time, because saved positions are counted from it.
- **STOP cannot recall a move already sent to the ESP32.** Cut motor power in an emergency.
- **Keep Dry run ticked** until the simulation and saved positions are proven correct.
- **Re-establish the reference** after a STOP during motion, a lost connection or an ESP32 error.

## 2. Installation and starting

1. Install Python 3, then the packages:

```
pip install PySide6 pyvista pyvistaqt numpy opencv-python-headless
```

2. Keep `robot_arm_twin_v5.py` and `ai_solver_engine.py` in the same folder. The engine imports the twin file by name.
3. Start the Twin first:

```
python robot_arm_twin_v5.py
```

4. Start the engine in a second terminal:

```
python ai_solver_engine.py
```

Run either file with `--selftest` to check its maths without opening a window.

| Twin option | Purpose |
| --- | --- |
| `--port 8766` | Use another port if 8765 is busy. Change the engine’s URL to match. |
| `--host 0.0.0.0` | Accept commands from other computers. Always add `--token`. |
| `--token abc123` | Require this token on every request. Enter it in the engine too. |
| `--no-server` | Run without the HTTP API. The engine cannot connect. |
| `--send "x 1 100 4"` | Send a command to a Twin that is already running. |

## 3. Digital Twin: screen and controls

The 3D view is on the left, with the log and command line under it. Four tabs are on the right: Status, Jog, Calibration and Setup.

### Top bar

| Control | What it does |
| --- | --- |
| Initialize | Declares the current pose as the reference and sets all step counts to 0. |
| Reset arm | Override OFF: resets only the virtual arm. Override ON: drives the steppers back to step 0, in the order Z, Y, X. |
| Reset camera, Top, Front, Side | Change the 3D viewpoint only. |
| Tip trail, Clear trail | Show or erase the path of the claw tip. |
| Manual override | Sends your commands to the real arm as well. Always OFF at startup. |
| ACTIVE / BUSY / DEACTIVE | Shows the state. Click it to switch availability for the engine. |
| STOP (Esc) | Stops motion, cancels the queue and cancels any job. |

- **ACTIVE:** initialised and idle, so it accepts jobs.
- **BUSY:** moving, simulating, waiting for approval or executing.
- **DEACTIVE:** not initialised, or switched off by you.

### Status tab

It shows the joint angles, Z height, servo angles, claw tip position, step counts and queued commands.

### Jog tab

1. **Stepper motors:** set **Steps** and **Delay (ms)**, then press X, Y or Z with + or −.
2. **Servos:** drag the Wrist or Claw slider. The command is sent when you release it.
3. **Script:** type one command per line and press **Run Script**. The script is simulated first and waits for **Approve**.
4. **Auto Approve:** approves automatically after the approval timeout. It is always off at startup.

### Command line

Type a command under the log and press Enter. The Up and Down keys recall earlier commands.

| Command | Meaning | Example |
| --- | --- | --- |
| `init` | Set the reference pose | `init` |
| `x`, `y`, `z` + direction, steps, delay | Move shoulder, elbow or lead screw | `x 1 100 4` |
| `w` + angle | Wrist servo | `w 90` |
| `c` + angle | Claw servo | `c 60` |
| `q` | Close the Twin | `q` |

Direction is `1` or `-1`, steps is a whole number, and delay is in milliseconds.

## 4. Digital Twin: setup and calibration

Do this once, and repeat it after any mechanical change. The Twin saves everything to `arm_twin_config.json`.

### 4.1 Arm dimensions and mechanics (Setup tab)

1. Enter **Upper arm length**, **Forearm length** and **Claw length** in cm. The built arm is 9.6 and 10.3 cm for the first two.
2. Set **Arm swings in** to **Horizontal (SCARA)**. The engine requires it.
3. Set **Lead screw moves** to match your build.
4. Jog each motor. If the virtual arm moves the opposite way to the real one, tick its **Invert** box.
5. Set **Wrist straight at**, **Claw closed at** and **Claw open at** to your servo angles.
6. Set the **ESP32 address**, normally `http://192.168.4.1`, and connect the computer to the ESP32’s network.

### 4.2 Steps per degree and per cm (Calibration tab)

1. Choose an **Axis**, for example Shoulder forward.
2. Move the real arm a known number of steps in that direction.
3. Measure the movement in degrees, or cm for Z.
4. Enter **Commanded steps** and **Measured movement**, then press **Add measurement**.
5. Repeat 3 or more times with different step counts.
6. Do the same for all six axis directions.

### 4.3 Belt ratio

Turning the shoulder also bends the elbow because of the belt.

1. Turn only the shoulder on the real arm.
2. Measure how far the elbow bent relative to the upper arm.
3. Enter **Shoulder turned** and **Elbow bent**, then press **Add measurement**.

### 4.4 Stepper travel limits

The engine will not start until all six limits are set.

1. Press **Initialize** with the arm in its reference pose.
2. Jog carefully towards one end of travel.
3. Choose the motor, press **Capture current** beside Minimum or Maximum, then **Save step limits**.
4. Repeat for both ends of all three motors. Each range must include 0.

### 4.5 Job settings (Setup tab)

| Setting | Use |
| --- | --- |
| Dry run | Ticked: approved jobs do not move the real arm. |
| Approval timeout | Delay before Auto Approve acts. |
| Pause between commands | Wait after each command sent to the ESP32. Increase it if moves overlap. |
| Shoulder, Elbow, Z min and max | Angle and height limits checked for every script. |

Leave **Also forward commands from the HTTP API** unticked if your other software already sends to the ESP32. Otherwise the arm moves twice.

## 5. Solver Engine: calibration

Work through the **Calibration** tab from top to bottom. Mount the camera firmly, high and as directly overhead as possible.

### 5.1 Camera

1. In **Index / file**, choose the camera number (0 to 4), or type the path of a test image.
2. Choose the **Resolution** and press **Connect camera**.

### 5.2 Colours (repeat for RED, BLUE and GREEN)

1. Choose the **Colour** and place an object of that colour in view.
2. Press **Pick colour by clicking the object**, then click its middle. This sets and saves the values.
3. Tick **Show mask preview** to check that the object is solid white and the background is black.
4. To fine-tune, move the Hue, Saturation and Value sliders, then press **Save colour**.

| Setting | Effect |
| --- | --- |
| Min area (px) | Ignores blobs smaller than this. |
| Min solidity | Rejects ragged shapes. Keep it near 0.85. |

If the log warns that two hue ranges overlap, pick those colours again.

### 5.3 Workspace

1. Enter **Length X**, the real length of edge BL–BR, in cm.
2. Enter **Width Y**, the real length of edge BL–TL. An A4 sheet with its long edge on BL–BR is 29.7 × 21.
3. Press **Select 4 corners** and click bottom-left, bottom-right, top-right, then top-left.

BL is position (0, 0). Redo the corners if the camera or sheet moves.

### 5.4 Robot placement

This tells the engine where the shoulder joint is. Choose one method.

- **Edge preset:** press **Shoulder at middle of BL-BR edge** if the arm sits exactly there.
- **Typed values:** enter Shoulder X, Shoulder Y and Arm zero heading, then press **Use typed values**. A heading of 90° points from BL–BR towards TL–TR.
- **Teach point (most accurate):**
  1. Initialize the Twin and turn **Manual override** on.
  2. Press **Clear**.
  3. Jog the claw over the sheet and lower it until it almost touches.
  4. Press **Teach point** and click the claw tip in the camera view.
  5. Raise the claw and repeat at 4 to 6 widely spread places.
  6. Check the **worst error** in the log. Aim for under 0.3 cm.

### 5.5 Rest and drop positions

Jog the arm to each place, then press the matching **Save current position** button.

| Position | Choose it so that |
| --- | --- |
| REST | The arm is out of the camera view and raised. Its Z is also the travel height. |
| RED, BLUE, GREEN | The claw is where that colour should be released, including its height. |

### 5.6 Z, claw and wrist

1. **Z descent steps:** the steps from travel height down to the object. The sign sets the direction, so confirm it moves down.
2. **Claw open** and **Claw closed:** the closed angle must grip without stalling the servo.
3. **Wrist default:** the wrist angle used at rest.
4. Tick **Wrist servo turns the opposite way** if the claw rotates the wrong way to match objects.

The engine saves to `camera_config.json` and `solver_config.json`. **Save all** and **Reload from disk** are at the bottom.

## 6. Running detection and daily operation

### Daily checklist

- [ ] Power the arm and put it in its reference pose.
- [ ] Connect the computer to the ESP32 network.
- [ ] Start the Twin, then the engine.
- [ ] Press **Initialize** in the Twin and check it shows ACTIVE.
- [ ] Check that the camera and sheet have not moved.
- [ ] Check **Dry run** and **Auto Approve** are set as you intend.

### First test (Dry run ticked)

1. Open **Detection & Solver** in the engine.
2. Check **Ready to start?** and fix any red items.
3. Place one object on the sheet. The solver previews its script before you start.
4. Press **Start detection**. The object must stay still briefly before the job is sent.
5. Watch the simulation in the Twin, then press **Approve**.
6. Repeat with each colour and with objects in different places.

Untick **Dry run** only after this works, and keep a hand near the motor power switch.

### How one pick works

1. The arm moves to travel height, then over the object.
2. It turns the wrist to the object’s short edge and opens the claw.
3. It lowers, closes the claw and lifts.
4. It moves to that colour’s drop position and releases.
5. It returns to REST, then the engine looks for the next object.

The object nearest the middle of the sheet is picked first.

### Stopping

- **Stop detection** in the engine prevents new jobs. A job already sent continues.
- **STOP** or Esc in the Twin cancels the job. If the real arm was moving, return it to the reference pose and press Initialize.

## 7. Troubleshooting

### Detection

| Problem | Fix |
| --- | --- |
| Camera not found | Try another index and close other apps using the camera. |
| Object not outlined | Pick the colour again and check the mask preview. |
| Grey outline with “too small” | Lower Min area. |
| Grey outline with “ragged shape” | Improve lighting or lower Min solidity slightly. |
| “outside workspace” | Check the corner order and the typed size. |
| Coordinates are wrong or swapped | Length X is BL–BR. Width Y is BL–TL. |

### Solver and jobs

| Message or problem | Fix |
| --- | --- |
| Not ready: ... | Complete the item it names. |
| Twin not connected | Start the Twin and check the URL and token. |
| Twin has no reference | Press Initialize. |
| Unreachable | Move the object closer to the arm’s reach. |
| Joint or step limit exceeded | Move the object, or check the limits and drop positions. |
| Object stays skipped | Fix the cause, then stop and start detection. |
| ESP32 command failed | Check Wi-Fi and address, then re-reference and Initialize. |

### Accuracy

| Miss pattern | Likely cause |
| --- | --- |
| Same distance and direction everywhere | Shoulder X or Y |
| Grows further from the shoulder | Heading, or the reference pose was off |
| Varies from place to place | Steps per degree, belt ratio, link lengths or backlash |
| Objects miss but taught points are accurate | Camera parallax: mount the camera higher and more overhead |

## 8. Reference

### HTTP API for other software

The default address is `http://127.0.0.1:8765`.

| Request | Purpose |
| --- | --- |
| `GET /cmd?c=x+1+100+4` | Run a command. Add `&wait=1` to wait until it finishes. |
| `POST /cmd` | Send plain text, one command per line, or JSON with `cmd` or `commands`. |
| `GET /state` | Angles, steps, claw position, status and job. |
| `POST /script` | Send `job_id` and `script` for simulation and approval. |
| `GET` or `POST /stop` | Stop motion and clear the queue. |

Send the token, if set, in the `X-Token` header. Requests from web pages in a browser are blocked.

Commands sent through `/cmd` move the real arm only when Manual override and API forwarding are both on.

### Configuration files

| File | Contents |
| --- | --- |
| `arm_twin_config.json` | Arm settings, calibration, measurements and step limits |
| `camera_config.json` | Camera, colours and workspace |
| `solver_config.json` | Twin URL, placement, positions, Z, claw and wrist |

Back up all three files once the system is calibrated.
