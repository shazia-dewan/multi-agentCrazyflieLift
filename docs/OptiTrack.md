# OptiTrack setup

Hardware flights take position and orientation from OptiTrack, not from the Crazyflie Flow deck. Motive on the lab PC tracks rigid bodies and streams them with NatNet. The flight laptop listens with OptiTrack’s Python client, and `run_hardware.py` converts each pose into the frame the policy was trained in.

This is the first-time setup. Rigid-body IDs are created in Motive and are different every time the bodies are rebuilt, so this page does not list old IDs.

Code in this repo:

- `code/src/hardware_model_testing/mocap_stream.py` listens to NatNet
- `code/src/hardware_model_testing/motive_frame.py` converts Motive’s Y-up frame to the policy’s Z-up frame
- `code/src/hardware_model_testing/run_hardware.py` is the flight script

The NatNet SDK is not in this repository. OptiTrack’s license does not allow us to redistribute it. Each group downloads it onto the flight laptop. Steps are below.

## 1. Turn on the capture system

Do this on the lab PC that runs Motive.

1. Turn on the OptiTrack camera system and wait until the cameras are up.
2. Plug the red OptiTrack USB security key into that PC. Motive will not run a licensed session without it.
3. Open Motive.

The cage is already calibrated. Create rigid bodies only.

## 2. Put both computers on TP-Link

Motive and the laptop have to be on the same network or NatNet has nothing to travel over.

1. On the Motive PC, join the Wi-Fi network named **TP-Link**.
2. On the flight laptop, join **TP-Link** as well.
3. Read each machine’s address. On the Motive PC, run `ipconfig` and use the TP-Link adapter. On a Mac laptop, use System Settings → Wi-Fi → Details, or `ipconfig getifaddr en0`.

The usual addresses on this network are:

| Machine | Role | Usual IP |
|---------|------|----------|
| Motive PC | NatNet server | `192.168.50.160` |
| Flight laptop | NatNet client | `192.168.50.161` |

Use the addresses you actually read. Campus Wi-Fi, a phone hotspot, or a different lab network will not see this stream.

If you change Wi-Fi after Motive is already open, reopen the Data Streaming pane and pick the TP-Link adapter again.

## 3. Stream with unicast

In Motive, open **View → Data Streaming**.

1. Turn **Broadcast Frame Data** on.
2. Set **Local Interface** to the Motive PC’s TP-Link address (usually `192.168.50.160`).
3. Set **Transmission Type** to **Unicast**.
4. Leave rigid-body streaming on.
5. Leave Motive’s up axis as **Y-up**. The flight script expects Y-up and converts it. Switching Motive to Z-up would convert twice.

Unicast sends packets only to the laptop you listed. Multicast is not used here. The flight script defaults to unicast

## 4. Create the rigid bodies

A rigid body is a named set of markers with its own position and orientation. You need one per drone, and one more if the drones will follow a physical object.

Each object needs at least three markers, in a shape that is not the same as any other body in the volume. Two drones with the same marker layout will swap identities. An equilateral triangle has no unique heading, so make the pattern asymmetric and keep the “forward” side obvious.

For each drone:

1. Mount the markers. Set the drone flat on the table with its nose pointing along Motive’s **+X** (the red axis in the 3D view). The policy was trained facing +X, with yaw near 0°.
2. In the Perspective view, drag-select only that drone’s markers.
3. Right-click and choose **Rigid Body → Create from Selected Markers**.
4. Select the new asset. In Properties, give it a name and write down the **Streaming ID**. That number is what you pass as `--mocap-rb-id`. It is not a number you choose, and it changes if you delete and recreate the body.
5. Pick the drone up and move it. The axis gizmo has to move with the markers. A gizmo that stays put while the markers move is not tracking.

Repeat for the second drone. If you are chasing a real object, create one more rigid body on that object and write down its Streaming ID separately. That ID is `--target-rb-id`, and it must not be one of the drone IDs.

Pass one `--mocap-rb-id` per radio URI, in the same order as `--uri`.

## 5. Download NatNet on the flight laptop

Download the **NatNet SDK** from OptiTrack’s developer tools:

https://optitrack.com/support/downloads/developer-tools.html

The Motive PC in this lab streams NatNet 4.x. Download that SDK (the Python sample used with it prints `NatNet Python Client 4.5`). Unzip it somewhere on the laptop, for example `~/NatNetSDK`. Do not commit it.

The flight script only needs the Python client folder:

```text
NatNetSDK/Samples/PythonClient/
    NatNetClient.py
    DataDescriptions.py
    MoCapData.py
    PythonSample.py
```

`NatNetClient.py` imports the two files next to it, so keep those three together. You will pass that folder to the flight script as `--mocap-sdk-dir`.

### Check the stream before arming a drone

From the Python client folder:

```bash
cd ~/NatNetSDK/Samples/PythonClient
python PythonSample.py
```

When it asks:

1. Select `1` for unicast (`0` is multicast).
2. Client Address: the laptop’s TP-Link IP.
3. Server Address: the Motive PC’s TP-Link IP.

If it connects, type `s` to request data descriptions and confirm the Streaming IDs you wrote down are the ones Motive is sending. Type `q` to quit.

A connection with no rigid bodies usually means streaming is off, the unicast remote IP is wrong, or the two machines are not both on TP-Link.

## 6. Fly with that stream

Activate `.venv` at the repo root, then run from `code/src/hardware_model_testing`.

On startup the script waits up to 8 seconds for each Streaming ID, prints `Mocap pose locked at [...]`, and prints yaw and tilt. With the drone flat and facing +X you want:

- yaw about **0°**
- tilt under **5°**

Yaw near ±180° or tilt over 10° means the rigid body axes are wrong. Delete it and create it again with the nose along +X. There is no yaw-offset flag. Tilt over 20° aborts the flight. `--level-at-start` removes a small constant tilt measured at rest and keeps the yaw. It will also hide a bad rigid body, so read the yaw and tilt line before trusting it.

`--target` is the start of the chase point in the policy frame. Set its XY from that drone’s `Mocap pose locked at [...]` line, and set Z to `1.0`. A target copied from another spot jumps the policy on the first step.

The table is **28.5 inches (0.72 m)** high. After the conversion, policy `z ≈ 0.72` is the table top and `z ≈ 0` is the floor. A height below about 0.72 m after takeoff is a fall off the table.

Replace the angle brackets and keep one Streaming ID per URI, in URI order.

```bash
cd code/src/hardware_model_testing
python run_hardware.py \
 --uri radio://0/80/2M/<DRONE_ADDRESS> \
 --checkpoint ../../rl_models/gpu/ppo_moving_target.pkl \
 --thrust-scale 0.85 \
 --mocap \
 --mocap-server 192.168.50.160 \
 --mocap-client 192.168.50.161 \
 --mocap-rb-id <DRONE_STREAMING_ID> \
 --mocap-sdk-dir ~/NatNetSDK/Samples/PythonClient \
 --level-at-start \
 --target <LOCK_X> <LOCK_Y> 1.0 \
 --duration 10 \
 --target-rb-id <OBJECT_STREAMING_ID> \
 --target-height 1.0 \
 --bound_range 3.0 \
 --rate-max 3 \
 --min-thrust 0.6
```

Two drones: pass two URIs, two `--thrust-scale` values, and two `--mocap-rb-id` values, in the same order. Point `--checkpoint` at `../../rl_models/gpu/MAPPO_moving_target_checkpoint` (a folder, not a `.pkl`). `--target` is the first drone’s lock. `--formation-offset 0.5` puts the second drone’s goal 0.5 m behind the chase point.

`--thrust-scale` depends on the drone and the battery. Start near `0.85` on a fresh pack and watch height. A scale that is too high climbs away; one that is too low never leaves the table. `--min-thrust 0.6` keeps the motors from cutting in the air. `--rate-max 3` is the command scaling used in this lab. The default of `1` is too weak and the drone drifts.

Drop `--target-rb-id` if you are not following a physical object. With an object, the script uses the object’s XY, holds Z at `--target-height`, and slides the chase point toward it no faster than `--target-max-speed` (default 0.2 m/s, the training limit). `--target-speed` is ignored in that mode. Walk the object at 0.2 m/s or slower. Hold it still for the first flight.

## What the script does with each pose

Motive publishes `(x, y-up, z)`. `motive_frame.py` always turns that into policy `(x, -z, y)`: swap Y/Z so Z is up, then negate Y so the cage is not mirrored. That Y flip is built in, not a flag.

Each control step overwrites that drone’s position and quaternion with the latest converted pose. Velocity is the change between the last two positions. The loop runs at about 37–42 Hz. The policy was trained at 50 Hz.

Motive 4.x does not send a tracking-valid flag. An untracked body keeps streaming its last pose, so a frozen pose looks live. `--target-lost-time` (default 0.5 s) lands a drone only when Motive stops sending new timestamps. It does not catch a repeated frozen pose. Before every flight, nudge the drone in Motive and confirm the pose moves.

`--max-height` (default 1.8 m) lands a climb. `--bound_range 3.0` is the cage-sized position bound.

## Flags

| Flag | What to pass |
|------|----------------|
| `--mocap` | on, to use NatNet instead of the Flow deck |
| `--mocap-server` | Motive PC IP on TP-Link |
| `--mocap-client` | laptop IP on TP-Link |
| `--mocap-sdk-dir` | `NatNetSDK/Samples/PythonClient` on the laptop |
| `--mocap-rb-id` | Streaming ID from Motive Properties, one per URI, same order |
| `--target-rb-id` | Streaming ID of the physical object, if you are chasing one |
| `--level-at-start` | on, after you have read yaw and tilt |
| `--target` | that drone’s lock XY and `z = 1.0` |
| `--target-height` | `1.0` |
| `--target-max-speed` | `0.2` |

## After a flight

`run_hardware.py` overwrites `code/src/hardware_model_testing/drone_obs.log` on the next run. Copy it out before you fly again:

```bash
cp drone_obs.log flight_01.log
```
