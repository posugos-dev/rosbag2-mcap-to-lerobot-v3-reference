#!/usr/bin/env python3
"""rosbag2_to_lerobot_v3.py -- convert a ROS 2 rosbag2 (MCAP storage) recording into a
LeRobotDataset v3 dataset, with an explicit topic->feature contract.

What it does
------------
    bag -->  topic inventory --> episode segmentation --> time alignment --> LeRobot v3

The three things that break silently in hand-written converters are handled explicitly:

1. **Topic -> feature mapping.** Nothing is inferred from topic names. Every dataset feature
   is declared in a JSON config (topic, message field, sync policy, tolerance). The converter
   refuses to run when a declared topic or message type is missing, and writes the resolved
   mapping and the list of ignored topics into its report.

2. **Episode boundaries and the timestamp reset.** v3 `timestamp` is *per episode*, starting
   at 0.0 (frame_index / fps). The converter segments the bag itself -- from an episode marker
   topic, or from a gap threshold -- and hands each episode to `save_episode()` separately, so
   a 30 s jump in bag time becomes 0.0. Both strategies can be run on the same bag and the
   resulting episode tables compared (see `--episode-by gap`).

3. **STATS that match v3.** Statistics are not hand-written. The dataset is written through
   the official `LeRobotDataset` writer, which computes per-episode stats with
   `compute_episode_stats` (histogram quantiles, 5000 bins, q01/q10/q50/q90/q99) and aggregates
   them into `meta/stats.json`. `verify_v3.py` re-derives those numbers independently.

Time alignment
--------------
Each dataset frame sits on a fixed grid -- `t = episode_start + i / fps` -- and every feature is
read from its own stream with one of two policies:

  hold     (default for state/action)  use the newest sample with ts <= t, if t - ts <= max_lag
  nearest  (default for images/tasks)  use the closest sample, if |t - ts| <= max_lag

A frame that cannot be filled for any required feature is dropped and counted, never padded with
zeros. The report lists, per topic, how many frames used each policy, the observed lag
distribution, and how many were dropped for what reason.

Usage
-----
    python3 reference/rosbag2_to_lerobot_v3.py convert \
        --bag fixture/rosbag2_so100_sim \
        --config reference/mapping.so100.json \
        --out dataset/so100_rosbag2_mcap \
        --image-format jpeg --overwrite

    # segmentation without relying on the marker topic
    python3 reference/rosbag2_to_lerobot_v3.py convert --bag fixture/rosbag2_so100_sim \
        --config reference/mapping.so100.json --out /tmp/gap --episode-by gap:5.0 --overwrite

Exit codes: 0 ok, 1 failed check, 2 usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np

IMAGE_TO_MSGTYPE = {"sensor_msgs/msg/CompressedImage": "compressed", "sensor_msgs/msg/Image": "raw"}
NUMPY_DTYPES = {"uint8": np.uint8, "float32": np.float32, "float64": np.float64}


# --------------------------------------------------------------------------- bag reading
def rel(path: str | Path) -> str:
    """Path as written into reports: relative to the working directory when possible."""
    p = Path(path).resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def open_bag(path: str | Path):
    """Open a rosbag2 directory or a bare .mcap file and hand back (reader, typestore)."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    reader = AnyReader([Path(path)], default_typestore=store)
    reader.open()
    return reader, store


def inventory(reader) -> list[dict]:
    rows = []
    for con in reader.connections:
        rows.append({"topic": con.topic, "msgtype": con.msgtype, "messages": con.msgcount})
    return sorted(rows, key=lambda r: r["topic"])


def read_topics(reader, store, topics: set[str]) -> dict[str, dict]:
    """Read the requested topics once, keeping (timestamp_ns, payload) per topic."""
    wanted = {c.id: c for c in reader.connections if c.topic in topics}
    out: dict[str, dict] = {t: {"ts": [], "payload": []} for t in topics}
    for con, ts, raw in reader.messages(connections=list(wanted.values())):
        msg = store.deserialize_cdr(raw, con.msgtype)
        payload = decode_message(con.msgtype, msg)
        out[con.topic]["ts"].append(ts)
        out[con.topic]["payload"].append(payload)
    for topic, rec in out.items():
        order = np.argsort(np.asarray(rec["ts"], dtype=np.int64), kind="stable")
        rec["ts"] = np.asarray(rec["ts"], dtype=np.int64)[order]
        rec["payload"] = [rec["payload"][i] for i in order]
    return out


def decode_message(msgtype: str, msg) -> dict:
    """Turn a ROS 2 message into plain numpy/scalar fields the mapper can pick from."""
    if msgtype == "sensor_msgs/msg/JointState":
        return {"name": list(msg.name), "position": np.asarray(msg.position, np.float64),
                "velocity": np.asarray(msg.velocity, np.float64),
                "effort": np.asarray(msg.effort, np.float64), "frame_id": msg.header.frame_id}
    if msgtype == "std_msgs/msg/Float64MultiArray":
        return {"data": np.asarray(msg.data, np.float64), "frame_id": ""}
    if msgtype == "std_msgs/msg/Float64":
        return {"data": np.asarray([msg.data], np.float64), "frame_id": ""}
    if msgtype == "std_msgs/msg/Int32":
        return {"data": np.asarray([msg.data], np.int64), "frame_id": ""}
    if msgtype == "std_msgs/msg/String":
        return {"data": str(msg.data), "frame_id": ""}
    if msgtype == "sensor_msgs/msg/CompressedImage":
        return {"data": bytes(np.asarray(msg.data, np.uint8)), "format": msg.format,
                "frame_id": msg.header.frame_id}
    if msgtype == "sensor_msgs/msg/Image":
        h, w = int(msg.height), int(msg.width)
        enc = str(msg.encoding).lower()
        arr = np.frombuffer(bytes(memoryview(msg.data)), np.uint8)
        if enc in ("rgb8", "bgr8"):
            arr = arr.reshape(h, int(msg.step))[:, : w * 3].reshape(h, w, 3)
            if enc == "bgr8":
                arr = arr[:, :, ::-1]
        elif enc in ("mono8", "8uc1"):
            arr = arr.reshape(h, int(msg.step))[:, :w]
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        else:
            raise ValueError(f"unsupported sensor_msgs/Image encoding {enc!r}")
        return {"data": np.ascontiguousarray(arr), "format": "raw", "frame_id": msg.header.frame_id}
    raise ValueError(f"no decoder for {msgtype}")


def decode_image(payload: dict) -> np.ndarray:
    if payload.get("format") == "raw":
        return payload["data"]
    from PIL import Image
    with Image.open(io.BytesIO(payload["data"])) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


# --------------------------------------------------------------------------- segmentation
def segment_episodes(rec: dict, strategy: str, fps: int, data_ts: np.ndarray,
                    boundary_tolerance_s: float | None = None) -> list[tuple[int, int]]:
    """Return [(start_ns, end_ns), ...] in bag time.

    strategy: "topic" (marker topic changes value) or "gap:<seconds>".
    data_ts: the union of timestamps of the mapped data streams; an episode ends at the next
    boundary, or at the last data sample + 1/fps, whichever comes first. Marker topics often
    carry only one message per episode, so the data extent -- not the marker stream -- decides
    where the episode really stops.
    """
    ts = rec["ts"]
    if len(ts) == 0:
        raise SystemExit("[stop] episode topic has no messages")
    if strategy == "topic":
        values = [int(np.asarray(p["data"]).ravel()[0]) for p in rec["payload"]]
        starts, current = [], None
        for t, v in zip(ts, values):
            if current is None or v != current:
                starts.append(int(t))
                current = v
        starts = sorted(set(starts))
    elif strategy.startswith("gap"):
        gap_ns = int(float(strategy.split(":", 1)[1]) * 1e9)
        starts = [int(ts[0])]
        for prev, cur in zip(ts[:-1], ts[1:]):
            if cur - prev > gap_ns:
                starts.append(int(cur))
    else:
        raise ValueError(f"unknown segmentation strategy {strategy!r}")

    ends = []
    tol = int((0.5 / fps if boundary_tolerance_s is None else float(boundary_tolerance_s)) * 1e9)
    for i, start in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else int(data_ts[-1]) + int(1e9 / fps) + 1
        # A sample stamped a fraction of a frame before a boundary belongs to the new episode:
        # sensor jitter routinely pulls the first sample of an episode ahead of its marker.
        lo = start - tol
        hi = nxt - tol if i + 1 < len(starts) else nxt
        inside = data_ts[(data_ts >= lo) & (data_ts < hi)]
        if len(inside) == 0:
            ends.append(start)                      # empty slice: reported, not silently skipped
        else:
            ends.append(min(nxt, int(inside[-1]) + int(1e9 / fps)))
    return list(zip(starts, ends))


# --------------------------------------------------------------------------- alignment
def align_stream(ts: np.ndarray, anchors: np.ndarray, policy: str, max_lag_ns: int,
                 max_ahead_ns: int = 0):
    """Index of the sample used for each anchor, and the lag; -1 where nothing is close enough.

    hold:    newest sample at or before the anchor (<= max_lag behind). When nothing is that
             recent -- the stream starts after the anchor, or a gap opens at an episode
             boundary -- the next sample may be used if it is at most max_ahead_ns later. That
             is the only place a converter is allowed to look forward; without it, the first
             frame after every boundary is lost to sensor jitter.
    nearest: closest sample in either direction, within max_lag_ns.
    """
    idx = np.full(len(anchors), -1, dtype=np.int64)
    lag = np.full(len(anchors), -1, dtype=np.int64)
    if len(ts) == 0:
        return idx, lag
    right = np.searchsorted(ts, anchors, side="right")
    if policy == "hold":
        cand = right - 1
        has = cand >= 0
        cand_safe = np.where(has, cand, 0)
        lag_safe = anchors - ts[cand_safe]
        ok = has & (lag_safe <= max_lag_ns)
        idx[ok] = cand_safe[ok]
        lag[ok] = lag_safe[ok]
        if max_ahead_ns > 0:
            nb = np.clip(right, 0, len(ts) - 1)
            ahead = ts[nb] - anchors
            ok2 = (~ok) & (ahead >= 0) & (ahead <= max_ahead_ns)
            idx[ok2] = nb[ok2]
            lag[ok2] = ahead[ok2]
    elif policy == "nearest":
        left = np.clip(right - 1, 0, len(ts) - 1)
        r = np.clip(right, 0, len(ts) - 1)
        d_left = np.abs(anchors - ts[left])
        d_right = np.abs(ts[r] - anchors)
        pick_left = d_left <= d_right
        cand = np.where(pick_left, left, r)
        d = np.where(pick_left, d_left, d_right)
        ok = d <= max_lag_ns
        idx[ok] = cand[ok]
        lag[ok] = d[ok]
    else:
        raise ValueError(f"unknown sync policy {policy!r}")
    return idx, lag


# --------------------------------------------------------------------------- dataset
def build_features(cfg: dict, state_dim: int, action_dim: int, image_shape, state_names, action_names) -> dict:
    feats = {}
    for key, spec in cfg["topics"].items():
        kind = spec["kind"]
        if kind == "state":
            feats[key] = {"dtype": "float32", "shape": (state_dim,), "names": state_names}
        elif kind == "action":
            feats[key] = {"dtype": "float32", "shape": (action_dim,), "names": action_names}
        elif kind == "image":
            feats[key] = {"dtype": "image", "shape": tuple(image_shape), "names": ["height", "width", "channels"]}
    return feats


def convert(args) -> dict:
    cfg = json.loads(Path(args.config).read_text())
    fps = int(cfg.get("fps", args.fps))
    toc = cfg["topics"]
    for spec in toc.values():
        spec.setdefault("sync", "nearest" if spec["kind"] in ("image", "task") else "hold")
        spec.setdefault("max_lag_s", 1.0 / fps)

    eps_cfg = cfg.get("episodes", {})
    if args.episode_by:
        strategy = args.episode_by
    elif eps_cfg.get("topic"):
        strategy = "topic:" + eps_cfg["topic"]
    else:
        strategy = f"gap:{eps_cfg.get('gap_s', 1.0)}"
    episode_topic = strategy.split(":", 1)[1] if strategy.startswith("topic:") else None
    want = {spec["topic"] for spec in toc.values()}
    if episode_topic:
        want.add(episode_topic)
    task_topic = cfg.get("task_topic")
    if task_topic:
        want.add(task_topic)

    reader, store = open_bag(args.bag)
    try:
        inv = inventory(reader)
        present = {row["topic"]: row for row in inv}
        missing = sorted(t for t in want if t not in present)
        if missing:
            raise SystemExit(f"[stop] topics declared in the config are not in the bag: {missing}\n"
                             f"       bag has: {sorted(present)}")
        records = read_topics(reader, store, want)
        storage = "mcap" if any(Path(args.bag).rglob("*.mcap")) else "unknown"
    finally:
        reader.close()

    # ---- mapping validation before any data is written
    state_key = next((k for k, s in toc.items() if s["kind"] == "state"), None)
    action_key = next((k for k, s in toc.items() if s["kind"] == "action"), None)
    image_keys = [k for k, s in toc.items() if s["kind"] == "image"]
    if not state_key or not action_key or not image_keys:
        raise SystemExit("[stop] the mapping needs at least one state, one action and one image feature")

    state_names = list(records[toc[state_key]["topic"]]["payload"][0].get("name") or [])
    if not state_names:
        state_names = [f"joint_{i}" for i in range(len(records[toc[state_key]["topic"]]["payload"][0]["data"]))]
    state_dim = len(np.asarray(records[toc[state_key]["topic"]]["payload"][0][toc[state_key]["field"]]))
    action_dim = len(np.asarray(records[toc[action_key]["topic"]]["payload"][0][toc[action_key]["field"]]))
    if state_dim != len(state_names):
        raise SystemExit(f"[stop] state topic declares {len(state_names)} names but {state_dim} values")
    first_img = decode_image(records[toc[image_keys[0]]["topic"]]["payload"][0])
    image_shape = first_img.shape

    data_ts = np.unique(np.concatenate([records[spec["topic"]]["ts"] for spec in toc.values()]))
    episodes = segment_episodes(records[episode_topic], "topic", fps, data_ts,
                                cfg.get("boundary_tolerance_s")) if episode_topic else \
        segment_episodes(records[densest_topic(records)], strategy, fps, data_ts,
                         cfg.get("boundary_tolerance_s"))

    out = Path(args.out).resolve()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"[stop] {out} already exists; pass --overwrite")
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    from lerobot.datasets import LeRobotDataset

    features = build_features(cfg, state_dim, action_dim, image_shape, state_names,
                              toc[action_key].get("names") or [f"cmd_{n}" for n in state_names])
    ds = LeRobotDataset.create(repo_id=cfg.get("repo_id", "local/rosbag2_to_v3"), fps=fps,
                               features=features, root=out,
                               robot_type=cfg.get("robot_type", "unknown_ros_robot"),
                               use_videos=False)

    default_task = cfg.get("task", "unspecified task")
    stats_per_topic = {k: {"used": 0, "missing": 0, "lags_ms": []} for k in toc}
    tasks_used: dict[str, int] = {}
    episode_rows = []
    digests = []

    for ep_i, (start, end) in enumerate(episodes):
        n_max = int(np.floor((end - start) * fps / 1e9))
        anchors = start + np.round(np.arange(max(n_max, 0)) * 1e9 / fps).astype(np.int64)
        anchors = anchors[anchors < end]
        picked = {}
        for key, spec in toc.items():
            max_lag = int(float(spec["max_lag_s"]) * 1e9)
            ahead = int(float(spec.get("max_ahead_s", spec["max_lag_s"])) * 1e9)
            picked[key] = align_stream(records[spec["topic"]]["ts"], anchors, spec["sync"], max_lag, ahead)
        if task_topic:
            t_idx, _ = align_stream(records[task_topic]["ts"], anchors, "nearest", 10**13)
            forces = [str(records[task_topic]["payload"][i]["data"]) if i >= 0 else default_task
                      for i in t_idx]
        else:
            forces = [default_task] * len(anchors)

        added = 0
        for i in range(len(anchors)):
            frame = {}
            missing_key = None
            for key, spec in toc.items():
                idx, lag = picked[key]
                j = int(idx[i])
                if j < 0:
                    missing_key = key
                    break
                payload = records[spec["topic"]]["payload"][j]
                if spec["kind"] == "image":
                    arr = decode_image(payload)
                    if arr.shape != image_shape:
                        raise SystemExit(f"[stop] image size changed inside {spec['topic']}: "
                                         f"{arr.shape} vs {image_shape}")
                    frame[key] = arr
                else:
                    frame[key] = np.asarray(payload[spec["field"]], dtype=np.float32).ravel()
                frame.setdefault("_lag", {})[key] = float(lag[i]) / 1e6
            if missing_key is not None:
                stats_per_topic[missing_key]["missing"] += 1
                continue
            for key in toc:
                stats_per_topic[key]["used"] += 1
            lags = frame.pop("_lag", {})
            for key, lag_ms in lags.items():
                stats_per_topic[key]["lags_ms"].append(lag_ms)
            frame["task"] = forces[i]
            tasks_used[forces[i]] = tasks_used.get(forces[i], 0) + 1
            ds.add_frame(frame)
            added += 1
            digests.append(hashlib.sha256(
                np.concatenate([frame[k] for k in (state_key, action_key)]).astype(np.float32).tobytes()
            ).digest()[:8])
        if added == 0:
            episode_rows.append({"episode_index": ep_i, "bag_start_ns": int(start), "bag_end_ns": int(end),
                                 "grid_frames": int(len(anchors)), "frames_written": 0,
                                 "dropped": int(len(anchors)), "bag_duration_s": round((end - start) / 1e9, 4),
                                 "dataset_duration_s": 0.0, "task": None, "skipped": "no aligned frames"})
            print(f"[ep {ep_i}] skipped: no aligned frames in {start}..{end}")
            continue
        ds.save_episode()
        first_task = forces[0] if forces else default_task
        episode_rows.append({
            "episode_index": ep_i,
            "bag_start_ns": int(start), "bag_end_ns": int(end),
            "grid_frames": int(len(anchors)), "frames_written": added,
            "dropped": int(len(anchors) - added),
            "bag_duration_s": round((end - start) / 1e9, 4),
            "dataset_duration_s": round((added - 1) / fps, 4) if added else 0.0,
            "task": first_task,
        })
        print(f"[ep {ep_i}] bag {start}..{end} grid={len(anchors)} written={added} "
              f"dropped={len(anchors)-added} task={first_task!r}")

    ds.finalize()

    jpeg_info = None
    if args.image_format == "jpeg":
        jpeg_info = reencode_images_to_jpeg(out, quality=args.jpeg_quality)
        jpeg_info["stats"] = recompute_image_stats(out)
        print(f"[jpeg] {jpeg_info['frames']} frames {jpeg_info['bytes_before']/1024:.0f} KiB -> "
              f"{jpeg_info['bytes_after']/1024:.0f} KiB (mean |dpixel| {jpeg_info['mean_abs_diff']:.2f}); "
              f"image stats recomputed from the stored bytes")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    report = {
        "bag": rel(args.bag),
        "storage": storage,
        "dataset": rel(out),
        "fps": fps,
        "episode_strategy": strategy,
        "frames": int(sum(r["frames_written"] for r in episode_rows)),
        "episodes": episode_rows,
        "tasks": tasks_used,
        "mapping": {k: {"topic": v["topic"], "field": v.get("field"), "kind": v["kind"],
                        "sync": v["sync"], "max_lag_s": v["max_lag_s"]} for k, v in toc.items()},
        "topic_inventory": inv,
        "ignored_topics": [r["topic"] for r in inv if r["topic"] not in want],
        "sync": {k: {"used": v["used"], "missing": v["missing"],
                     "lag_ms_max": round(max(v["lags_ms"]), 3) if v["lags_ms"] else None,
                     "lag_ms_mean": round(float(np.mean(v["lags_ms"])), 3) if v["lags_ms"] else None}
                 for k, v in stats_per_topic.items()},
        "image_format": args.image_format,
        "jpeg": jpeg_info,
        "bytes": total,
        "data_digest": hashlib.sha256(b"".join(digests)).hexdigest()[:32],
        "features": {k: {"dtype": v["dtype"], "shape": list(v["shape"])} for k, v in features.items()},
    }
    return report


def densest_topic(records: dict) -> str:
    """For gap-based segmentation we need *some* stream's timestamps; use the densest one."""
    return max(records, key=lambda t: len(records[t]["ts"]))


def reencode_images_to_jpeg(root: Path, quality: int = 90) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    meta = json.loads((root / "meta" / "info.json").read_text())
    image_keys = [k for k, v in meta["features"].items() if v.get("dtype") == "image"]
    before = after = frames = 0
    diff = 0.0
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in image_keys:
            idx = table.column_names.index(key)
            col = table.column(idx).combine_chunks()
            new_bytes = []
            for scalar in col:
                raw = scalar["bytes"].as_py()
                before += len(raw)
                with Image.open(io.BytesIO(raw)) as im:
                    ref = np.asarray(im.convert("RGB"), dtype=np.float32)
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
                jpg = buf.getvalue()
                with Image.open(io.BytesIO(jpg)) as back:
                    diff += float(np.mean(np.abs(np.asarray(back.convert("RGB"), np.float32) - ref)))
                after += len(jpg)
                frames += 1
                new_bytes.append(jpg)
            table = table.set_column(idx, key, pa.StructArray.from_arrays(
                [pa.array(new_bytes, type=pa.binary()), pa.array([""] * len(new_bytes), type=pa.string())],
                names=["bytes", "path"]))
        ep = table.column("episode_index").to_numpy(zero_copy_only=False)
        bounds = np.concatenate(([0], np.nonzero(np.diff(ep))[0] + 1, [len(ep)]))
        writer = pq.ParquetWriter(str(path), table.schema, compression="snappy", use_dictionary=True)
        try:
            for s, e in zip(bounds[:-1], bounds[1:]):
                writer.write_table(table.slice(int(s), int(e - s)), row_group_size=int(e - s))
        finally:
            writer.close()
    return {"frames": frames, "quality": quality, "bytes_before": before, "bytes_after": after,
            "mean_abs_diff": round(diff / max(1, frames), 3), "image_keys": image_keys}


# --- statistics of the *stored* image bytes -------------------------------------------------
# v3 statistics describe the frames that end up in the dataset. The writer computes them from
# the lossless PNG it wrote, so a lossy re-encode afterwards silently invalidates them: on this
# fixture, JPEG q90 moved the per-channel image stats by ~4e-4. When --image-format jpeg is used,
# the image statistics are therefore recomputed here from the stored bytes, for both stats.json
# and the per-episode stats columns in meta/episodes.
_QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
_STAT_KEYS = ["min", "max", "mean", "std", "count", *[f"q{int(q * 100):02d}" for q in _QUANTILES]]


def _hist_stats(values: np.ndarray, bins: int = 5000) -> dict[str, np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v.reshape(-1, 1)
    n, dim = v.shape
    out = {"min": v.min(0), "max": v.max(0), "mean": v.mean(0),
           "std": np.sqrt(np.maximum(0.0, (v ** 2).mean(0) - v.mean(0) ** 2)),
           "count": np.array([n])}
    for key in [f"q{int(q * 100):02d}" for q in _QUANTILES]:
        out[key] = np.empty(dim)
    for d in range(dim):
        edges = np.linspace(out["min"][d] - 1e-10, out["max"][d] + 1e-10, bins + 1)
        hist, _ = np.histogram(v[:, d], bins=edges)
        cum = np.cumsum(hist)
        for q, key in zip(_QUANTILES, [f"q{int(qq * 100):02d}" for qq in _QUANTILES]):
            target = q * n
            idx = int(np.searchsorted(cum, target))
            if idx == 0:
                val = edges[0]
            elif idx >= len(cum):
                val = edges[-1]
            else:
                before = cum[idx - 1]
                in_bin = cum[idx] - before
                val = edges[idx] if in_bin == 0 else \
                    edges[idx] + (target - before) / in_bin * (edges[idx + 1] - edges[idx])
            out[key][d] = val
    return out


def _aggregate_episode_stats(per_episode: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    means = np.stack([s["mean"] for s in per_episode])
    variances = np.stack([s["std"] ** 2 for s in per_episode])
    counts = np.stack([np.asarray(s["count"]) for s in per_episode])
    total = counts.sum(0)
    while counts.ndim < means.ndim:
        counts = np.expand_dims(counts, -1)
    total_mean = (means * counts).sum(0) / total
    delta = means - total_mean
    agg = {"min": np.stack([s["min"] for s in per_episode]).min(0),
           "max": np.stack([s["max"] for s in per_episode]).max(0),
           "mean": total_mean, "count": total,
           "std": np.sqrt(((variances + delta ** 2) * counts).sum(0) / total)}
    for key in [f"q{int(q * 100):02d}" for q in _QUANTILES]:
        vals = np.stack([s[key] for s in per_episode])
        agg[key] = vals.min(0) if int(key[1:]) <= 50 else vals.max(0)
    return agg


def _sample_indices(n: int) -> list[int]:
    num = n if n < 100 else min(int(n ** 0.75), 10_000)
    return np.round(np.linspace(0, n - 1, max(num, 1))).astype(int).tolist()


def _decode_stored_frame(raw: bytes) -> np.ndarray:
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def recompute_image_stats(root: Path) -> dict:
    """Recompute image statistics from the bytes actually stored in the dataset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    img_keys = [k for k, v in info["features"].items() if v.get("dtype") == "image"]
    if not img_keys:
        return {"image_keys": []}
    data_files = sorted((root / "data").rglob("*.parquet"))
    data = (pa.concat_tables([pq.read_table(p) for p in data_files]) if len(data_files) > 1
            else pq.read_table(data_files[0]))
    ep_idx = np.asarray(data.column("episode_index").to_pylist())
    starts = np.concatenate(([0], np.nonzero(np.diff(ep_idx))[0] + 1))
    stops = np.append(starts[1:], len(ep_idx))
    groups = {int(ep_idx[s]): (int(s), int(e)) for s, e in zip(starts, stops)}

    per_ep: dict[str, list[dict]] = {k: [] for k in img_keys}
    for ep in sorted(groups):
        s, e = groups[ep]
        for key in img_keys:
            col = data.column(key).to_pylist()
            frames = [_decode_stored_frame(col[i]["bytes"]) for i in range(s, e)]
            sample = [frames[i] for i in _sample_indices(len(frames))]
            st = _hist_stats(np.stack(sample).astype(np.float64).reshape(-1, 3))
            st = {k: (v if k == "count" else (v / 255.0).reshape(3, 1, 1)) for k, v in st.items()}
            st["count"] = np.array([len(frames)])
            per_ep[key].append(st)

    stats = json.loads((root / "meta" / "stats.json").read_text())
    for key in img_keys:
        agg = _aggregate_episode_stats(per_ep[key])
        stats[key] = {}
        for stat in _STAT_KEYS:
            if stat == "count":
                stats[key][stat] = [int(np.asarray(agg["count"]).ravel()[0])]
            else:
                stats[key][stat] = np.asarray(agg[stat]).reshape(3, 1, 1).tolist()
    (root / "meta" / "stats.json").write_text(json.dumps(stats))

    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        ep_ids = [int(x) for x in table.column("episode_index").to_pylist()]
        for key in img_keys:
            for stat in _STAT_KEYS:
                name = f"stats/{key}/{stat}"
                if name not in table.column_names:
                    continue
                if stat == "count":
                    values = [[int(per_ep[key][ep]["count"].ravel()[0])] for ep in ep_ids]
                else:
                    values = [np.asarray(per_ep[key][ep][stat]).reshape(3, 1, 1).tolist() for ep in ep_ids]
                idx = table.column_names.index(name)
                table = table.set_column(idx, name, pa.array(values, type=table.schema.field(name).type))
        pq.write_table(table, path)
    return {"image_keys": img_keys, "recomputed": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="rosbag2/MCAP -> LeRobotDataset v3 converter")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("convert", help="convert a bag")
    c.add_argument("--bag", required=True, help="rosbag2 directory or .mcap file")
    c.add_argument("--config", required=True, help="topic mapping JSON")
    c.add_argument("--out", required=True, help="output dataset directory")
    c.add_argument("--fps", type=int, default=0, help="override the fps in the config")
    c.add_argument("--episode-by", help="topic:<topic> or gap:<seconds>; overrides the config")
    c.add_argument("--image-format", choices=("png", "jpeg"), default="png")
    c.add_argument("--jpeg-quality", type=int, default=90)
    c.add_argument("--report", help="write the conversion report JSON here")
    c.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd != "convert":
        ap.print_help()
        return 2
    report = convert(a)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("dataset", "fps", "frames", "bytes", "data_digest")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
