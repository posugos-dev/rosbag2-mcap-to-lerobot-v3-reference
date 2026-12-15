#!/usr/bin/env python3
"""make_fixture_rosbag2.py -- build a small, real ROS 2 rosbag2 (MCAP storage) fixture.

Why this exists
---------------
There is no public reference implementation for `rosbag2/MCAP -> LeRobotDataset v3`, and
recorded robot bags cannot be redistributed. This script records a *real* rosbag2 directory
(`metadata.yaml` + `.mcap`, CDR-serialized ROS 2 messages) from a MuJoCo scene, so the
conversion pipeline can be tested end to end with ordinary ROS 2 tooling.

What is inside the bag (all fully synthetic)
--------------------------------------------
  /joint_states                 sensor_msgs/msg/JointState        50 Hz, 6 joints (arm state)
  /arm_controller/commands      std_msgs/msg/Float64MultiArray    50 Hz, 6 joint commands (action)
  /camera/front/image_raw/compressed   sensor_msgs/msg/CompressedImage 15 Hz, JPEG, 128x128
  /camera/wrist/image_raw/compressed   sensor_msgs/msg/CompressedImage 15 Hz, JPEG, 128x128
  /episode_index                std_msgs/msg/Int32               one message per episode start
  /task_instruction             std_msgs/msg/String              one message per episode start
  /gripper/effort               std_msgs/msg/Float64             50 Hz, NOT mapped on purpose

Deliberate properties that make it useful as a test fixture
-----------------------------------------------------------
1. Topics are asynchronous and run at different rates (50 Hz vs 15 Hz) with sub-ms jitter,
   so a converter has to do real time alignment instead of index matching.
2. Episode start timestamps jump by ~30 s (as if three separate recordings were concatenated
   into one bag). A converter that keeps absolute bag time produces non-monotonic episode
   boundaries -- the second documented failure point.
3. The image topic timestamps carry a 5 ms sensor latency, and there is one unmapped numeric
   topic, so implicit topic->feature inference is possible but wrong.
4. Two episodes share task A and one uses task B, so `tasks.parquet` has more than one row.

It needs only free software: mujoco, numpy, pillow, rosbags (which pulls in the `mcap`
storage plugin). No ROS 2 installation, no network, no proprietary assets.

Usage
-----
  MUJOCO_GL=egl python3 reference/make_fixture_rosbag2.py \
      --out fixture/rosbag2_so100_sim --episodes 3 --frames 40 --fps 15 --img 128
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

# A 5-DOF arm + parallel gripper, roughly SO-100 shaped. Primitive geoms only (no meshes),
# so the fixture is a few hundred KB and needs no downloads.
ARM_XML = """<mujoco model="so100_like_5dof_gripper">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" integrator="implicit"/>
  <size njmax="500" nconmax="200"/>
  <visual>
    <global offwidth="320" offheight="240"/>
    <quality shadowsize="1024"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.9 0.9 0.9" rgb2="0.75 0.75 0.75"/>
    <material name="grid" texture="grid" texrepeat="4 4" reflectance="0.05"/>
    <material name="arm" rgba="0.85 0.35 0.15 1"/>
    <material name="dark" rgba="0.2 0.2 0.22 1"/>
    <material name="cube" rgba="0.15 0.35 0.85 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="table" type="plane" size="0.6 0.6 0.01" material="grid"/>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.05 0.02" pos="0 0 0.02" material="dark"/>
      <body name="link1" pos="0 0 0.04">
        <joint name="shoulder_pan" armature="0.01" damping="0.6" type="hinge" axis="0 0 1" range="-1.9 1.9"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.06" size="0.022" material="arm"/>
        <body name="link2" pos="0 0 0.06">
          <joint name="shoulder_lift" armature="0.01" damping="0.6" type="hinge" axis="0 1 0" range="-1.7 1.7"/>
          <geom type="capsule" fromto="0 0 0 0.12 0 0" size="0.018" material="arm"/>
          <body name="link3" pos="0.12 0 0">
            <joint name="elbow_flex" armature="0.01" damping="0.6" type="hinge" axis="0 1 0" range="-1.7 1.7"/>
            <geom type="capsule" fromto="0 0 0 0.11 0 0" size="0.016" material="arm"/>
            <body name="link4" pos="0.11 0 0">
              <joint name="wrist_flex" armature="0.01" damping="0.4" type="hinge" axis="0 1 0" range="-1.7 1.7"/>
              <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.014" material="arm"/>
              <body name="link5" pos="0.05 0 0">
                <joint name="wrist_roll" armature="0.005" damping="0.2" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
                <geom type="cylinder" size="0.012 0.012" euler="0 1.5708 0" material="dark"/>
                <body name="gripper_base" pos="0.02 0 0">
                  <geom type="box" size="0.015 0.03 0.012" material="dark"/>
                  <body name="finger_left" pos="0.015 0.02 0">
                    <joint name="gripper" damping="0.5" type="slide" axis="0 1 0" range="-0.02 0.0"/>
                    <geom type="box" size="0.02 0.005 0.01" material="dark"/>
                  </body>
                  <body name="finger_right" pos="0.015 -0.02 0">
                    <joint name="gripper_mirror" damping="0.5" type="slide" axis="0 -1 0" range="-0.02 0.0"/>
                    <geom type="box" size="0.02 0.005 0.01" material="dark"/>
                  </body>
                  <camera name="wrist" pos="0.03 0 0.02" xyaxes="0 -1 0 0 0 1" fovy="70"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="cube" pos="0.20 0.06 0.02">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.018 0.018 0.018" material="cube" mass="0.03"/>
    </body>
    <camera name="front" pos="0.55 -0.35 0.30" xyaxes="0.55 0.83 0 -0.35 0.23 0.91" fovy="60"/>
  </worldbody>
  <actuator>
    <position name="shoulder_pan"   joint="shoulder_pan"   kp="25" ctrlrange="-1.9 1.9"/>
    <position name="shoulder_lift"  joint="shoulder_lift"  kp="25" ctrlrange="-1.7 1.7"/>
    <position name="elbow_flex"     joint="elbow_flex"     kp="20" ctrlrange="-1.7 1.7"/>
    <position name="wrist_flex"     joint="wrist_flex"     kp="12" ctrlrange="-1.7 1.7"/>
    <position name="wrist_roll"     joint="wrist_roll"     kp="8"  ctrlrange="-2.8 2.8"/>
    <position name="gripper"        joint="gripper"        kp="10" ctrlrange="-0.02 0"/>
    <position name="gripper_mirror" joint="gripper_mirror" kp="10" ctrlrange="-0.02 0"/>
  </actuator>
</mujoco>
"""

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = ["front", "wrist"]
TASK_A = "pick up the blue cube and close the gripper"
TASK_B = "push the blue cube toward the left edge of the table"

BASE_EPOCH_S = 1_700_000_000.0     # fixed, reproducible wall clock for the bag
EPISODE_GAP_S = 30.0               # separate recordings concatenated into one bag


def build_bag(args) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    out = Path(args.out).resolve()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"[stop] {out} already exists; pass --overwrite to rebuild")
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.name}_so100_like.xml").write_text(ARM_XML)
    try:
        shown = out.relative_to(Path.cwd()).as_posix()
    except ValueError:
        shown = out.name

    store = get_typestore(getattr(Stores, args.ros_distro))
    T = store.types
    JointState, Float64MultiArray = T["sensor_msgs/msg/JointState"], T["std_msgs/msg/Float64MultiArray"]
    CompressedImage, Int32, String, Float64 = (
        T["sensor_msgs/msg/CompressedImage"], T["std_msgs/msg/Int32"],
        T["std_msgs/msg/String"], T["std_msgs/msg/Float64"],
    )
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]

    def stamp(t_s: float):
        ns = int(round(t_s * 1e9))
        return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)

    def header(t_s: float, frame_id: str):
        return Header(stamp=stamp(t_s), frame_id=frame_id)

    model = mujoco.MjModel.from_xml_string(ARM_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.img, width=args.img)
    rng = np.random.default_rng(args.seed)

    qidx = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS[:5]]
    grip_q = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    cube_q = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]

    state_dt = 1.0 / args.state_hz
    substeps = max(1, round(state_dt / model.opt.timestep))
    ticks = sum(1 for _ in range(int(np.ceil(args.frames / args.fps / state_dt)) + 1))

    topics = {
        "/joint_states": ("sensor_msgs/msg/JointState", 0),
        "/arm_controller/commands": ("std_msgs/msg/Float64MultiArray", 0),
        "/camera/front/image_raw/compressed": ("sensor_msgs/msg/CompressedImage", 0),
        "/camera/wrist/image_raw/compressed": ("sensor_msgs/msg/CompressedImage", 0),
        "/episode_index": ("std_msgs/msg/Int32", 0),
        "/task_instruction": ("std_msgs/msg/String", 0),
        "/gripper/effort": ("std_msgs/msg/Float64", 0),
    }
    last_ns = {t: 0 for t in topics}
    episodes = []

    with Writer(out, version=args.bag_version, storage_plugin=StoragePlugin.MCAP) as writer:
        conns = {t: writer.add_connection(t, mt, typestore=store) for t, (mt, _) in topics.items()}

        def emit(topic: str, t_bag_s: float, msg) -> None:
            nonlocal last_ns
            ns = int(round(t_bag_s * 1e9))
            if ns <= last_ns[topic]:           # keep every topic strictly time ordered
                ns = last_ns[topic] + 1
            last_ns[topic] = ns
            topics[topic] = (topics[topic][0], topics[topic][1] + 1)
            writer.write(conns[topic], ns, store.serialize_cdr(msg, msg.__msgtype__))

        for ep in range(args.episodes):
            base = BASE_EPOCH_S + ep * EPISODE_GAP_S
            last_ns = {t: 0 for t in topics}     # per-topic monotonicity is global, ns is absolute
            task = TASK_B if ep == args.episodes - 1 else TASK_A
            mujoco.mj_resetData(model, data)
            data.qpos[:] = 0.0
            data.qpos[cube_q:cube_q + 3] = [
                0.10 + rng.uniform(-0.03, 0.03), 0.06 + rng.uniform(-0.03, 0.03), 0.02]
            data.qpos[cube_q + 3:cube_q + 7] = [1, 0, 0, 0]
            data.ctrl[:] = 0.0
            mujoco.mj_forward(model, data)

            emit("/episode_index", base, Int32(data=ep))
            emit("/task_instruction", base + 1e-4, String(data=task))

            start = np.array([0.0, 0.6, -0.8, 0.4, 0.0])
            goal = np.array([rng.uniform(-0.5, 0.5), rng.uniform(1.0, 1.4), rng.uniform(-0.5, -0.2),
                             rng.uniform(0.2, 0.6), rng.uniform(-0.6, 0.6)])
            duration = args.frames / args.fps
            rendered_upto = -1
            n_state = n_img = 0

            for k in range(ticks):
                t = k * state_dt
                if t > duration + 1e-9:
                    break
                a = min(1.0, t / max(1e-9, duration * 0.7))
                q = start + a * (goal - start) + 0.01 * rng.standard_normal(5) * (1 - a)
                grip = -0.02 if t > duration * 0.55 else 0.0
                cmd = np.concatenate([q, [grip]]).astype(np.float64)
                data.ctrl[:] = np.concatenate([cmd, [grip]])
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                jitter = lambda s: float(rng.uniform(-s, s))            # noqa: E731
                state = np.array([data.qpos[model.jnt_qposadr[j]] for j in qidx]
                                 + [float(data.qpos[model.jnt_qposadr[grip_q]])])
                emit("/joint_states", base + t + jitter(0.001),
                     JointState(header=header(base + t, "base_link"), name=list(JOINTS),
                                position=state.astype(np.float64),
                                velocity=np.zeros(0), effort=np.zeros(0)))
                emit("/arm_controller/commands", base + t + jitter(0.001),
                     Float64MultiArray(layout=T["std_msgs/msg/MultiArrayLayout"](
                         dim=[], data_offset=0), data=cmd))
                emit("/gripper/effort", base + t + jitter(0.001),
                     Float64(data=float(abs(grip) * 12.0 + rng.uniform(0, 0.05))))
                n_state += 1

                want_img = int(np.floor(t * args.fps + 1e-9))
                if want_img > rendered_upto:
                    rendered_upto = want_img
                    for cam in CAMS:
                        renderer.update_scene(data, camera=cam)
                        rgb = renderer.render()
                        buf = io.BytesIO()
                        Image.fromarray(rgb).save(buf, "JPEG", quality=args.jpeg_quality)
                        emit(f"/camera/{cam}/image_raw/compressed",
                             base + t + args.image_latency_s + jitter(0.0005),
                             CompressedImage(header=header(base + t, f"{cam}_optical_frame"),
                                             format="jpeg",
                                             data=np.frombuffer(buf.getvalue(), dtype=np.uint8)))
                        n_img += 1

            episodes.append({"episode_index": ep, "task": task,
                             "bag_start_s": base, "bag_end_s": base + duration,
                             "state_messages": n_state, "image_messages_per_camera": n_img,
                             "expected_frames_at_fps": args.frames})

    renderer.close()
    (out.parent / f"{out.name}_truth.json").write_text(json.dumps({
        "bag": shown, "ros_distro": args.ros_distro, "state_hz": args.state_hz,
        "fps": args.fps, "img": args.img, "joints": JOINTS, "cameras": CAMS,
        "episode_gap_s": EPISODE_GAP_S, "episodes": episodes,
        "topic_message_counts": {t: topics[t][1] for t in topics},
    }, indent=1))
    print(f"[done] rosbag2 written: {shown}")
    for t, (mt, n) in topics.items():
        print(f"  {t:38s} {mt:34s} {n:5d} msgs")
    return {"bag": str(out), "episodes": episodes}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a synthetic ROS 2 rosbag2 (MCAP) fixture")
    ap.add_argument("--out", required=True, help="output rosbag2 directory")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--frames", type=int, default=40, help="frames per episode at --fps")
    ap.add_argument("--fps", type=int, default=15, help="frame rate of the dataset to be built")
    ap.add_argument("--state-hz", type=int, default=50, help="rate of joint state / command topics")
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--jpeg-quality", type=int, default=88)
    ap.add_argument("--image-latency-s", type=float, default=0.005,
                    help="camera timestamp offset (simulated sensor latency)")
    ap.add_argument("--ros-distro", default="ROS2_HUMBLE")
    ap.add_argument("--bag-version", type=int, default=9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    build_bag(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
