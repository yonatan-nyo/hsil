# Multi-Bone & Sensor Visual Feedback — Implementation Plan

This document outlines the architecture for upgrading the MVP to support **Multiple Bone Markers** and **Real-time Sensor Integration** (Vibration/Audio). The core feature is that when the sensor detects high activity (e.g., loud drilling sound or intense vibration), the specific bone that is currently being targeted by the drill will visually "heat up" (turn Red), and then gradually "cool down" (fade to Yellow/Brown) over time.

## Architecture Decisions
- **Hardware Choice**: We will use a dedicated **Arduino IoT sensor setup** connected via Serial USB to gather physical drill vibration/audio data. The Python backend will leverage `pyserial` to ingest this data asynchronously.

## Proposed Changes

### 1. Multi-Bone Tracking Engine
Currently, the tracker stops searching after it finds `ID=1`. We will upgrade the system to track exactly 3 bone markers simultaneously (generated as IDs 1, 4, and 5).

#### [MODIFY] [core/tracker.py](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/core/tracker.py)
- Change `BONE_MARKER_ID = 1` to a list `BONE_MARKER_IDS = [1, 4, 5]`
- Update [TrackerState](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/core/tracker.py#263-281) to store a dictionary of bone poses instead of single variables:
  `state.bones = { 1: {"tvec": tvec, "rvec": rvec, "heat": 0.0}, 4: ... }`
- The trajectory line (AR) and distance metrics will be calculated dynamically towards the **closest active bone** to the drill tip.

---

### 2. Sensor Integration & "Heat" Logic
We will introduce a new module to handle asynchronous sensor data reading from the Arduino IoT hardware, so it doesn't slow down the camera's FPS.

#### [NEW] [core/sensor.py](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/core/sensor.py)
- A background `Thread` that continuously records noise/vibration level. This will read from the **Arduino Serial Port (IoT)** natively using `pyserial`.
- Exposes `get_current_intensity()` to be read by [main.py](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/main.py).

#### [MODIFY] [main.py](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/main.py)
- Initialize the `SensorListener` on app startup.
- In the tracking loop, if `sensor_intensity > THRESHOLD`:
  - Find the bone marker currently closest to the `drill_tip`.
  - Spike that bone's "heat" state drastically: `bone.heat = min(1.0, bone.heat + 0.3)`.
- Every frame, gradually decay the heat of all bones to create the "cooling" effect: 
  `bone.heat = max(0.0, bone.heat - 0.02)`.

---

### 3. Dynamic 3D Heat Visualization
The 3D Scene must dynamically render multiple bone objects and change their `base_color` based on their independent heat levels.

#### [MODIFY] [core/renderer_3d.py](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/core/renderer_3d.py)
- Refactor the codebase to loop through all detected bones in `state.bones`.
- Calculate the interpolated color based on `heat` (0.0 to 1.0):
  - `Heat = 0.0` ➔ Normal Brown [(70, 80, 110)](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/main.py#351-389)
  - `Heat = 0.5` ➔ Warning Yellow [(0, 200, 255)](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/main.py#351-389)
  - `Heat = 1.0` ➔ Critical Red [(0, 0, 255)](file:///Users/yonatanedwardnjoto/Documents/lomba/surgical_tracking/main.py#351-389)
- Render multiple `_BONE_VERTS` meshes at their respective relative coordinate positions, applying the calculated color.

## Verification Plan
### Automated & Manual Testing
1. **Mock Testing**: Initially override the sensor input with keyboard presses (e.g., holding `Spacebar` simulates drill vibration).
2. **Visual Check**:
   - Point the drill at `Bone ID 1`, hold spacebar ➔ `Bone 1` should turn Red.
   - Release spacebar ➔ `Bone 1` should slowly turn yellow, then back to brown over ~2 seconds.
   - Quickly move the drill to `Bone ID 4` and press spacebar ➔ `Bone 4` turns Red, while `Bone 1` continues cooling independently.
3. **Hardware Test**: Connect the real microphone or Serial sensor, turn on the actual drill, and observe the heat spikes in the 3D scene triggered purely by the physical feedback.
