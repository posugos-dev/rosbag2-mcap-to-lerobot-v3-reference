# rosbag2 / MCAP and MuJoCo → LeRobotDataset v3: conversion and verification reference

A working, verifiable reference for turning **ROS 2 recordings** (`rosbag2`, MCAP) and **MuJoCo
simulation** into a **LeRobotDataset v3** — plus the checks that catch the three silent failures.

The gap is known: there is no public reference for `rosbag2/MCAP -> LeRobotDataset v3`, and the
people who need one keep hitting the same three walls (LeRobot issue **#5130**): topic-to-feature
mapping, the per-episode timestamp reset, and the v3 `stats.json` keyset with its quantile
estimation. This repository holds a recorded fixture, a converter, an independent verifier and the
measurements.

Nothing here needs a ROS 2 installation, a GPU, a paid service, or network access after install.

```
reference/
  make_fixture_rosbag2.py      records the fixture bag from a MuJoCo scene (7 topics, 3 episodes)
  rosbag2_to_lerobot_v3.py     bag -> v3 converter with an explicit topic contract
  mapping.so100.json           that contract
  verify_v3.py                 30 checks + 6 negative controls, emits JSON and Markdown
reports/verification_report.md the result of the run shipped here, check by check
reports/convert_report.json    the conversion report the verifier reads (resolved mapping, ignored topics)
fixture/rosbag2_so100_sim_so100_like.xml   the MuJoCo scene the fixture is recorded from
fixture/rosbag2_so100_sim_truth.json       what the recording holds: episodes, bag times, topic counts
```

## Where the pieces live

| piece | location |
|---|---|
| converter, verifier, mapping contract, verification report | this repository |
| the built dataset itself (browse, load, download) | [hanminhyeong/so100-rosbag2-mcap-lerobot-v3-reference](https://huggingface.co/datasets/hanminhyeong/so100-rosbag2-mcap-lerobot-v3-reference) |
| the recorded bag `fixture/rosbag2_so100_sim/rosbag2_so100_sim.mcap` (787 KB) and the raw JSON reports | [hanminhyeong/so100-rosbag2-mcap-lerobot-v3-reference](https://huggingface.co/datasets/hanminhyeong/so100-rosbag2-mcap-lerobot-v3-reference) — `fixture/` and `reports/` there |

## The dataset this reference builds

| | |
|---|---|
| format | LeRobotDataset `v3.0` |
| robot | `so100_like_sim` — 5-DOF arm + parallel gripper, MuJoCo, primitive geoms only |
| episodes / frames | 3 / 120 |
| fps | 15 |
| observations | `observation.state` (6 joint positions), `observation.images.front`, `observation.images.wrist` (128×128 JPEG) |
| action | `action` (6 joint position commands) |
| tasks | 2 instructions, one per episode group |
| size | 551 KB (JPEG q90 frames); the same data with PNG frames is 1.99 MB |

The recording is synthetic but recorded through ordinary ROS 2 messages, keeping the awkward parts
of real recordings:

- state and command topics run at **50 Hz**, cameras at **15 Hz**, with sub-millisecond jitter — so
  index matching fails and real time alignment is required;
- each episode's bag time **jumps by 30 s** (three separate recordings in one bag);
- camera timestamps carry a **5 ms** sensor latency;
- one numeric topic (`/gripper/effort`) exists but is **not mapped**, so implicit name-based
  inference is possible and wrong;
- episodes 0–1 share a task, episode 2 uses another, so `tasks.parquet` has two rows.

## Quickstart

```bash
pip install "lerobot[dataset]" mujoco pillow rosbags mcap numpy pyarrow

# 1. record the fixture bag (needs EGL or another MuJoCo GL backend) — or fetch it from the HuggingFace repo instead
MUJOCO_GL=egl python3 reference/make_fixture_rosbag2.py \
    --out fixture/rosbag2_so100_sim --episodes 3 --frames 40 --fps 15 --img 128

# 2. convert
python3 reference/rosbag2_to_lerobot_v3.py convert \
    --bag fixture/rosbag2_so100_sim --config reference/mapping.so100.json \
    --out dataset/so100_rosbag2_mcap --image-format jpeg --report reports/convert_report.json

# 3. verify (30 checks + 6 deliberately broken copies of the dataset)
python3 reference/verify_v3.py --dataset dataset/so100_rosbag2_mcap \
    --bag fixture/rosbag2_so100_sim --convert-report reports/convert_report.json \
    --out reports/verification_report --mutants
```

Result of the run shipped here, on `lerobot 0.7.1`, `rosbags 0.11.11`, `mcap 1.7.0`,
`mujoco 4.1.0`, `numpy 2.5.4`, Python 3.12:

```
[verify] 30/30 checks passed, mutants caught 6/6
```

## Failure point 1 — topic → feature mapping

**How it fails quietly.** Someone maps `/joint_states` to the action because the name is obvious, or
maps the command topic to both state and action, or keeps the joint order that arrived in the first
message and loses it later. Shapes still match, training still runs, and the policy learns from
labels that are wrong.

**What this reference does.** The mapping is a **declared contract**, never an inference:

```json
"observation.state": {"kind": "state",  "topic": "/joint_states", "field": "position",
                      "sync": "hold",    "max_lag_s": 0.0667},
"action":           {"kind": "action", "topic": "/arm_controller/commands", "field": "data",
                      "sync": "hold",    "max_lag_s": 0.0667},
"observation.images.front": {"kind": "image", "topic": "/camera/front/image_raw/compressed",
                      "sync": "nearest", "max_lag_s": 0.0334}
```

The converter refuses to run when a declared topic or message type is missing, records the resolved
mapping and the ignored topics in its report, and takes joint names from the message only after
checking that the count matches the data.

**What the verifier proves** (all from the written dataset and the bag, not from the converter):

| check | evidence in this run |
|---|---|
| every mapped topic exists in the bag, with a semantic role | 4 mapped, 7 topics in bag |
| unmapped topics are listed, not dropped silently | `/gripper/effort` |
| state/action widths match the declared feature shapes | 6 and 6 |
| joint name order identical in every bag episode | `shoulder_pan … gripper` ×3 |
| state and action are different streams (catches a role swap) | max abs diff 5.6e-01 |
| the two camera feeds are distinct (catches a duplicated feed) | mean pixel diff 84.4 |

## Failure point 2 — the per-episode timestamp reset at boundaries

**How it fails quietly.** In v3, `timestamp` is *per episode*: it starts at 0.0 and advances by
`1/fps`, i.e. `frame_index / fps`. A converter that keeps absolute bag time produces episode 1
starting at `1700000030.0` instead of `0.0`. The frames look fine; slicing, video indexing and any
`delta_timestamps` logic built on that column are then wrong.

**What this reference does.** The converter segments the bag itself — from an episode marker topic
or from a gap threshold — and hands each episode to `save_episode()` separately, so the writer
derives `timestamp` from a fresh `frame_index`. Two details that actually bite:

- **marker-first, data-extent-second.** A marker topic usually publishes one message per episode, so
  the *end* of an episode cannot come from the marker stream; it is the last data sample inside the
  window plus one frame period.
- **a sub-frame boundary tolerance.** Sensor jitter routinely pushes the first sample of an episode
  a fraction of a millisecond *before* its marker. Without a tolerance, that sample leaks into the
  previous episode and the first frame of the new one has no as-of value. Here the tolerance is half
  a frame period.

**What the verifier proves** (three episodes, each starting 30 s later in bag time):

| check | evidence in this run |
|---|---|
| every episode starts at `timestamp == 0.0` | ep0/1/2 = 0.00e+00 |
| frame spacing is exactly `1/fps`, strictly increasing | max `abs(dt − 1/fps)` = 1.8e-07 s |
| last frame equals `(n−1)/fps` | 2.6000 vs 2.6000, all episodes |
| bag wall-clock time is dropped at the boundary | 1700000000 s → 0.000 s, 1700000030 s → 0.000 s |
| `frame_index` restarts at 0, `index` stays contiguous | starts `[0,0,0]`, `index` 0…119 |
| episode count equals distinct markers in the bag | 3 markers, 3 episodes |
| no frame is lost to the boundary | 40/40 frames per episode, 0 dropped |

## Failure point 3 — the v3 stats keyset and quantile estimation

**How it fails quietly.** `meta/stats.json` is what normalisation reads. Three separate traps:

1. **The keyset is fixed**: `min`, `max`, `mean`, `std`, `count`, `q01`, `q10`, `q50`, `q90`, `q99`.
   Not "every percentile", not `q05`. A missing key is only discovered by the loader that needs it.
2. **The quantiles are histogram estimates**, not `numpy.percentile`: 5000 bins whose edges come
   from the batch's own min/max (padded by 1e-10), with linear interpolation inside the containing
   bin.
3. **The dataset-level quantiles are an envelope, not a global quantile.** v3 computes statistics
   *per episode* and then aggregates: min for `q ≤ 50`, max for `q > 50`, weighted mean/std. Exact
   global quantiles cannot be recovered from per-episode summaries, so the format does not pretend
   to. A converter that ships `numpy.percentile` over all frames ships a **different contract**.

This last point is not a rounding difference. Measured on this dataset, against what the format
actually ships:

| feature | vs per-episode envelope (correct) | vs global histogram | vs numpy global percentile |
|---|---|---|---|
| `observation.state` | 0.00e+00 | 3.60e-01 | 3.60e-01 |
| `action` | 0.00e+00 | 4.05e-01 | 4.06e-01 |

0.36–0.41 radians of joint-space error in the normalisation bounds, with no error message anywhere.
The converter avoids it by writing through the official `LeRobotDataset` writer, and the verifier
proves it without importing the writer's statistics code: it re-derives every number from the
written parquet files with a separate implementation of the documented recipe.

| check | evidence in this run |
|---|---|
| every feature carries exactly the v3 keyset | 9 features |
| `count` equals the frame count | 120 |
| stat shapes follow the layout (image `(3,1,1)`, vector `(dim,)`) | ok |
| recomputed vector stats match `stats.json` | worst delta 9.5e-08 |
| recomputed image stats match `stats.json` | worst delta 5.6e-17 |
| image statistics normalised to `[0,1]` | min 0.000, max 1.000 |
| quantiles follow the aggregation rule, not numpy's | 0.0 vs 0.0; numpy differs by 0.41 |
| per-episode stats in `meta/episodes` match recomputation | `q50` delta 0.0 |

### One more trap, found and fixed

Statistics describe **the bytes that are stored**. The writer computes them from the lossless PNG it
wrote, so re-encoding to JPEG afterwards leaves stats describing frames that are no longer there.
Measured drift at q90: **4.1e-4 per channel** — silent, and enough to fail an independent
re-derivation. The converter therefore recomputes image statistics from the stored bytes when
`--image-format jpeg` is used: 551 KB instead of 1.99 MB, every check still passing.

## Alignment, spelled out

Each dataset frame sits on a fixed grid, `t = episode_start + i / fps`, and every feature is read
from its own stream:

| policy | meaning | used for |
|---|---|---|
| `hold` | newest sample at or before the anchor, within `max_lag_s` | state, action |
| `hold` + `max_ahead_s` | when nothing is that recent (stream start, or the gap at a boundary), take the next sample if it is within `max_ahead_s` | state, action |
| `nearest` | closest sample in either direction, within `max_lag_s` | images, task strings |

A frame with any missing required feature is **dropped and counted**, never zero-filled. In this run
nothing was dropped; observed lag per topic:

| feature | frames | dropped | mean lag | max lag |
|---|---|---|---|---|
| `observation.state` | 120 | 0 | 9.6 ms | 20.5 ms |
| `action` | 120 | 0 | 8.9 ms | 21.0 ms |
| `observation.images.front` | 120 | 0 | 11.6 ms | 18.8 ms |
| `observation.images.wrist` | 120 | 0 | 11.5 ms | 18.8 ms |

## Negative controls

A check that cannot fail is decoration. Every run with `--mutants` copies the dataset six times,
breaks one thing in each copy, and requires the checks to notice:

| mutant | expected to trip | actually caught by |
|---|---|---|
| timestamps kept in bag time | FP2-1 | FP2-1, FP2-2, FP2-3, FP3-4 |
| stats quantiles from numpy over all frames | FP3-4 / FP3-7 | FP3-4, FP3-7 |
| stats keyset missing `q10`/`q90` | FP3-1 | FP3-1 |
| `observation.state` filled from the command topic | FP1-7 | FP1-7, FP3-4, FP3-7, FP3-8 |
| `frame_index` never restarts at 0 | FP2-5 | FP2-5, FP3-4 |
| `observation.images.wrist` filled with `front` frames | FP1-8 | FP1-8, FP3-5 |

## Bonus: the same dataset straight from MuJoCo

`evidence/mujoco_direct_v3/` — shipped with its run files on the [HuggingFace repo](https://huggingface.co/datasets/hanminhyeong/so100-rosbag2-mcap-lerobot-v3-reference) as `evidence/` — is a second dataset built directly from the simulator without a bag, verified with a separate 14-check market/registration gate (`evidence/mujoco_builder_verify.json`, 14/14). Two independent paths producing v3 from the same scene is the cheapest way to see that the
format — not the pipeline — is what is being exercised.

## Structure of the generated dataset

```
dataset/so100_rosbag2_mcap/
  data/chunk-000/file-000.parquet          frames, state/action, JPEG bytes, indices
  meta/info.json                           v3.0, fps, features, totals, splits
  meta/stats.json                          min/max/mean/std/count/q01/q10/q50/q90/q99
  meta/tasks.parquet                       task strings and task_index
  meta/episodes/chunk-000/file-000.parquet per-episode lengths, index ranges, per-episode stats
```

Reading it back is the usual:

```python
from lerobot.datasets import LeRobotDataset
ds = LeRobotDataset("local/so100_rosbag2_mcap", root="dataset/so100_rosbag2_mcap")
print(ds.num_episodes, ds.num_frames, ds.fps)          # 3 120 15
frame = ds[0]                                           # images come back as (3,128,128) float32
```

## Need this adapted to your own recordings?

The reference is deliberately concrete: a declared mapping contract, a converter and an
independent verifier. Adapting it to another robot or another recording stack is mostly a
mapping file plus a review of the alignment policies.

If you want a second pair of eyes on a dataset you already produced — or the conversion done
for your recordings — write to **[posugos@gmail.com](mailto:posugos@gmail.com)** with:

- the robot and the joint list,
- the ROS 2 topics (or the source format: MCAP, rosbag2, HDF5, custom),
- roughly how many episodes and hours, and the camera setup,
- what the dataset is for (training, evaluation, a submission).

You will get a reply with scope, what the verification would cover, and a timeline. Questions
about the method itself are welcome in the [repository issues](https://github.com/posugos-dev/rosbag2-mcap-to-lerobot-v3-reference/issues), which also
keeps the answer useful to the next person.

If your dataset already exists and you would rather have it checked than built, there is a
fixed-scope option: a **LeRobot Dataset Check** — ten checks against one dataset (v2.1 or
v3.0), each marked pass / warning / fail with the evidence behind it, delivered as a written
report. It runs the same verifier logic as this repository, on your data:
[payhip.com/b/9E0qu](https://payhip.com/b/9E0qu).

## Limits

- The bag is synthetic: a MuJoCo scene recorded through ROS 2 messages. It exercises timing, jitter,
  mismatched rates, boundary gaps and an unmapped topic, but not one specific robot's noise, dropped
  messages, or compressed-depth quirks.
- Checks prove what the dataset and the bag can prove. A wrong topic with the right shape cannot be
  detected from the files alone — which is exactly why the mapping is a declared contract and the
  verifier prints the mapping it was given.
- The statistics comparison is against an independent reimplementation of the documented v3 recipe.
  If upstream changes that recipe, the report must be regenerated (`verify_v3.py --mutants`).
- Video features (`dtype="video"`), depth maps, and multi-chunk datasets are out of scope here. The
  converter writes `dtype="image"`; video is a different stats path.

## References

Each claim above traces to one of these sources.

| what it supports | source |
|---|---|
| the missing `rosbag2/MCAP -> v3` reference and the three failure points | [LeRobot issue #5130](https://github.com/huggingface/lerobot/issues/5130) |
| LeRobot source and release history | [huggingface/lerobot](https://github.com/huggingface/lerobot) |
| LeRobot docs: dataset format and tooling | [huggingface.co/docs/lerobot/datasets](https://huggingface.co/docs/lerobot/datasets) |
| LeRobot install and Python API | [huggingface.co/docs/lerobot](https://huggingface.co/docs/lerobot/index) |
| rosbag2 format, `metadata.yaml`, storage plugins | [ros2/rosbag2](https://github.com/ros2/rosbag2) |
| the MCAP container used for the recording | [mcap.dev](https://mcap.dev/) |
| `sensor_msgs/JointState` fields used for state and commands | [ROS 2 Humble JointState](https://docs.ros.org/en/humble/p/sensor_msgs/msg/JointState.html) |
| `sensor_msgs/CompressedImage` fields used for the cameras | [ROS 2 Humble CompressedImage](https://docs.ros.org/en/humble/p/sensor_msgs/msg/CompressedImage.html) |
| the reader/writer used instead of a full ROS 2 install | [rosbags source](https://gitlab.com/ternaris/rosbags) / [rosbags on PyPI](https://pypi.org/project/rosbags/) |
| the MCAP Python package | [mcap on PyPI](https://pypi.org/project/mcap/) |
| the simulator behind the fixture | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) |
| the "looks right, normalises wrong" quantile method | [numpy.percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html) |
| parquet layout of `data/` and `meta/` | [Apache Arrow Python docs](https://arrow.apache.org/docs/python/) |
| frame decoding in the verifier | [Pillow docs](https://pillow.readthedocs.io/en/stable/) |

## AI disclosure

The converter, the verifier, this README and every number in it were produced with AI
assistance. Nothing is estimated by hand: each claim above is re-checked by the commands shown
above and by the reports in `reports/`, and every external fact links to its official source.
Where the reference is limited (synthetic bag, one robot shape, image features only), the
Limits section says so.

## License

MIT — see [LICENSE](LICENSE). Applies to the code, the fixture recording and the generated
dataset. The dataset is synthetic, produced by the scripts in this repository; no third-party
data is included.
