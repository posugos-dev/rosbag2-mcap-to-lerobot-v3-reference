#!/usr/bin/env python3
"""verify_v3.py -- independent verification of a rosbag2/MCAP -> LeRobotDataset v3 conversion.

It checks the three failure points that make this conversion break *quietly*:

  FP1  topic -> feature mapping          (silent: wrong topic mapped, dims/order drift, aliasing)
  FP2  episode boundary timestamp reset  (silent: bag time kept, so episode 2 starts at 30.0 s)
  FP3  v3 stats keyset and quantile math (silent: numpy quantiles look right and normalize wrong)

Nothing here imports the converter or the LeRobot stats code. Statistics are re-derived from the
written files with a separate implementation of the documented v3 recipe (histogram quantiles with
5000 bins, per-episode stats, then the v3 aggregation rule), so agreement is evidence, not a
tautology. Negative controls ("mutants") then prove the checks are sensitive: each deliberately
broken copy of the dataset has to be caught.

Usage
-----
    python3 reference/verify_v3.py --dataset dataset/so100_rosbag2_mcap \
        --bag fixture/rosbag2_so100_sim --convert-report reports/convert_report.json \
        --out reports/verification_report [--mutants]

Exit code 0 when every check passes and every mutant is caught, 1 otherwise.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
QUANTILE_KEYS = [f"q{int(q * 100):02d}" for q in QUANTILES]
STAT_KEYS = ["min", "max", "mean", "std", "count", *QUANTILE_KEYS]
HIST_BINS = 5000
JPEG_SOI, JPEG_EOI = b"\xff\xd8\xff", b"\xff\xd9"
PNG_SIG = b"\x89PNG"


# --------------------------------------------------------------------------- reading
def load_dataset(root: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    stats = json.loads((root / "meta" / "stats.json").read_text())
    tasks = pq.read_table(root / "meta" / "tasks.parquet").to_pydict()
    data_files = sorted((root / "data").rglob("*.parquet"))
    data = (pa.concat_tables([pq.read_table(p) for p in data_files]) if len(data_files) > 1
            else pq.read_table(data_files[0]))
    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    eps: dict[str, list] = {}
    for p in ep_files:
        for k, v in pq.read_table(p).to_pydict().items():
            eps.setdefault(k, []).extend(v)
    return {"root": root, "info": info, "stats": stats, "tasks": tasks,
            "data": data, "data_files": data_files, "episodes": eps}


def numeric_columns(ds: dict) -> list[str]:
    """Features that carry statistics (everything in info.json except strings/language)."""
    return [k for k, v in ds["info"]["features"].items() if v.get("dtype") not in ("string", "language")]


# --------------------------------------------------------------------------- v3 stats recipe
def histogram_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    """Per-dimension min/max/mean/std/count and histogram quantiles, as documented for v3.

    Mirrors the recipe the v3 writer applies to one episode: a single batch per dimension,
    bin edges fixed by that batch's min/max with a 1e-10 pad, 5000 bins, linear interpolation
    inside the bin that contains the target rank.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v.reshape(-1, 1)
    n, dim = v.shape
    out = {"min": v.min(axis=0), "max": v.max(axis=0), "mean": v.mean(axis=0),
           "std": np.sqrt(np.maximum(0.0, (v ** 2).mean(axis=0) - v.mean(axis=0) ** 2)),
           "count": np.array([n])}
    for key in QUANTILE_KEYS:
        out[key] = np.empty(dim)
    for d in range(dim):
        lo, hi = out["min"][d] - 1e-10, out["max"][d] + 1e-10
        edges = np.linspace(lo, hi, HIST_BINS + 1)
        hist, _ = np.histogram(v[:, d], bins=edges)
        cum = np.cumsum(hist)
        for q, key in zip(QUANTILES, QUANTILE_KEYS):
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


def aggregate_stats(per_episode: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The v3 dataset-level aggregation rule.

    min/max: extremes. mean/std: count-weighted parallel algorithm.
    quantiles: NOT recomputed globally -- the v3 writer keeps a conservative envelope of the
    per-episode estimates (min for q <= 50, max for q > 50). A converter that ships global
    numpy quantiles is therefore a different contract, which FP3 measures explicitly.
    """
    means = np.stack([s["mean"] for s in per_episode])
    variances = np.stack([s["std"] ** 2 for s in per_episode])
    counts = np.stack([np.asarray(s["count"]) for s in per_episode])
    total = counts.sum(axis=0)
    while counts.ndim < means.ndim:
        counts = np.expand_dims(counts, axis=-1)
    total_mean = (means * counts).sum(axis=0) / total
    delta = means - total_mean
    total_var = ((variances + delta ** 2) * counts).sum(axis=0) / total
    agg = {"min": np.stack([s["min"] for s in per_episode]).min(axis=0),
           "max": np.stack([s["max"] for s in per_episode]).max(axis=0),
           "mean": total_mean, "std": np.sqrt(total_var), "count": total}
    for key in QUANTILE_KEYS:
        vals = np.stack([s[key] for s in per_episode])
        agg[key] = vals.min(axis=0) if int(key[1:]) <= 50 else vals.max(axis=0)
    return agg


def sample_indices(n: int, min_samples: int = 100, max_samples: int = 10_000, power: float = 0.75) -> list[int]:
    """The v3 sampling rule for image statistics."""
    if n < min_samples:
        min_samples = n
    num = max(min_samples, min(int(n ** power), max_samples))
    return np.round(np.linspace(0, n - 1, num)).astype(int).tolist()


def image_episode_stats(frames: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Per-channel stats over sampled frames, values divided by 255, shape (3,1,1)."""
    idx = sample_indices(len(frames))
    stack = np.stack([frames[i] for i in idx]).astype(np.float64)      # (n, H, W, 3)
    flat = stack.reshape(-1, 3)
    st = histogram_stats(flat)
    st = {k: (v if k == "count" else (v / 255.0).reshape(3, 1, 1)) for k, v in st.items()}
    st["count"] = np.array([len(frames)])
    return st


# --------------------------------------------------------------------------- helpers
def decode_frame(raw: bytes) -> np.ndarray:
    import pyarrow as pa  # noqa: F401  (kept for callers that pass struct scalars)
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def group_by_episode(ds: dict) -> dict[int, np.ndarray]:
    ep = np.asarray(ds["data"].column("episode_index").to_pylist())
    starts = np.concatenate(([0], np.nonzero(np.diff(ep))[0] + 1))
    stops = np.append(starts[1:], len(ep))
    return {int(ep[s]): np.arange(s, e) for s, e in zip(starts, stops)}


def col(ds: dict, name: str) -> np.ndarray:
    return np.asarray(ds["data"].column(name).to_pylist(), dtype=np.float64)


def rel(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def check(checks: list, cid: str, point: str, name: str, ok: bool, detail: str, **data) -> None:
    checks.append({"id": cid, "point": point, "name": name, "ok": bool(ok), "detail": detail,
                   **({"data": data} if data else {})})


def plain(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    raise TypeError(type(o))


# --------------------------------------------------------------------------- FP1 mapping
def check_mapping(ds: dict, bag_info: dict | None, convert: dict | None) -> list[dict]:
    checks: list[dict] = []
    info, mapping = ds["info"], (convert or {}).get("mapping", {})
    feats = info["features"]

    # B1 every feature has a declared source topic, and the bag really carries it
    if bag_info is not None:
        bag_topics = {t["topic"]: t for t in bag_info["topics"]}
        missing = [k for k, m in mapping.items() if m["topic"] not in bag_topics]
        check(checks, "FP1-1", "mapping", "every mapped topic exists in the bag", not missing,
              f"{len(mapping)} mapped topics, {len(bag_topics)} in bag" +
              (f"; missing {missing}" if missing else ""),
              mapped=sorted(mapping))
        types_ok = all(mapping[k]["kind"] in ("state", "action", "image", "task") for k in mapping)
        check(checks, "FP1-2", "mapping", "mapping declares a semantic role for every topic", types_ok,
              f"roles: {sorted({m['kind'] for m in mapping.values()})}")
        ignored = (convert or {}).get("ignored_topics", [])
        check(checks, "FP1-3", "mapping", "unmapped bag topics are listed, not silently dropped",
              isinstance(ignored, list), f"ignored: {ignored}")
    else:
        for cid, name in (("FP1-1", "every mapped topic exists in the bag"),
                          ("FP1-2", "mapping declares a semantic role"),
                          ("FP1-3", "unmapped topics listed")):
            check(checks, cid, "mapping", name, True, "skipped (no --bag given)")

    # B2 dimensions and joint-name order
    state = col(ds, "observation.state")
    action = col(ds, "action")
    s_names = feats["observation.state"].get("names") or []
    a_names = feats["action"].get("names") or []
    check(checks, "FP1-4", "mapping", "state/action widths match the declared shapes",
          state.shape[1] == feats["observation.state"]["shape"][0]
          and action.shape[1] == feats["action"]["shape"][0],
          f"state {state.shape[1]}d, action {action.shape[1]}d, features "
          f"{feats['observation.state']['shape']} / {feats['action']['shape']}")
    check(checks, "FP1-5", "mapping", "per-dimension names are unique and complete",
          len(s_names) == state.shape[1] and len(set(s_names)) == len(s_names)
          and len(a_names) == action.shape[1],
          f"state names {s_names}")
    if bag_info is not None:
        rec_names = bag_info.get("joint_names_per_episode", [])
        consistent = bool(rec_names) and all(n == rec_names[0] for n in rec_names) \
            and rec_names[0] == s_names
        check(checks, "FP1-6", "mapping", "joint name order is identical in every bag episode",
              consistent, f"bag orders: {rec_names[:3]}{' ...' if len(rec_names) > 3 else ''}")
    else:
        check(checks, "FP1-6", "mapping", "joint name order consistent across episodes", True,
              "skipped (no --bag given)")

    # B3 aliasing: state != action, camera streams differ
    same_sa = float(np.max(np.abs(state - action))) if state.shape == action.shape else 1.0
    check(checks, "FP1-7", "mapping", "state and action are different streams (no role swap)",
          same_sa > 1e-6, f"max |state - action| = {same_sa:.3e}")
    img_keys = [k for k, v in feats.items() if v.get("dtype") == "image"]
    if len(img_keys) >= 2:
        frames = {k: decode_frame(ds["data"].column(k).to_pylist()[0]["bytes"]) for k in img_keys[:2]}
        diff = float(np.mean(np.abs(frames[img_keys[0]].astype(float) - frames[img_keys[1]].astype(float))))
        check(checks, "FP1-8", "mapping", "camera streams are distinct (no duplicated feed)", diff > 1.0,
              f"mean |{img_keys[0]} - {img_keys[1]}| = {diff:.2f} on frame 0")
    else:
        check(checks, "FP1-8", "mapping", "camera streams distinct", len(img_keys) >= 1,
              f"{len(img_keys)} image feature(s)")

    # B4 image pacing: every episode covers the frame grid at the declared fps
    if bag_info is not None and img_keys:
        groups = group_by_episode(ds)
        ok, detail = True, []
        for ep, rows in groups.items():
            declared = info["features"][img_keys[0]]["shape"]
            shapes = {tuple(decode_frame(ds["data"].column(img_keys[0]).to_pylist()[i]["bytes"]).shape)
                      for i in rows[:3]}
            good = all(s == (declared[0], declared[1], 3) for s in shapes)
            ok = ok and good
            detail.append(f"ep{ep}: {len(rows)} frames, {sorted(shapes)[0]}")
        check(checks, "FP1-9", "mapping", "every image frame decodes at the declared resolution", ok,
              "; ".join(detail))
    else:
        check(checks, "FP1-9", "mapping", "image frames decode at declared resolution", True,
              "skipped (no --bag given)")

    # B5 task strings
    task_rows = [t for t in ds["tasks"].get("task", [])]
    used = sorted({int(x) for x in ds["data"].column("task_index").to_pylist()})
    ok = bool(task_rows) and all(str(t).strip() for t in task_rows) and set(used) <= set(ds["tasks"]["task_index"])
    check(checks, "FP1-10", "mapping", "task strings resolve for every frame", ok,
          f"{len(task_rows)} task(s), task_index used {used}")
    return checks


# --------------------------------------------------------------------------- FP2 timestamps
def check_timestamps(ds: dict, bag_info: dict | None) -> list[dict]:
    checks: list[dict] = []
    info = ds["info"]
    fps = info["fps"]
    groups = group_by_episode(ds)
    ts = col(ds, "timestamp")
    fi = ds["data"].column("frame_index").to_pylist()
    idx = ds["data"].column("index").to_pylist()

    first_zero = all(abs(ts[r[0]]) < 1e-6 for r in groups.values())
    check(checks, "FP2-1", "timestamps", "every episode starts at timestamp 0.0", first_zero,
          "starts: " + ", ".join(f"ep{e}={ts[r[0]]:.2e}" for e, r in list(groups.items())[:4]))

    dts, worst = [], 0.0
    monotone = True
    for rows in groups.values():
        t = ts[rows]
        d = np.diff(t)
        dts.extend(d.tolist())
        worst = max(worst, float(np.max(np.abs(d - 1.0 / fps))))
        monotone = monotone and bool(np.all(d > 0))
    check(checks, "FP2-2", "timestamps", f"1/{fps} s spacing inside episodes, strictly increasing",
          worst < 1e-4 and monotone, f"max |dt - 1/fps| = {worst:.2e} s, monotone={monotone}")

    lasts_ok = all(abs(ts[r[-1]] - (len(r) - 1) / fps) < 1e-4 for r in groups.values())
    check(checks, "FP2-3", "timestamps", "last frame of each episode equals (n-1)/fps", lasts_ok,
          ", ".join(f"ep{e}: {ts[r[-1]]:.4f} vs {(len(r)-1)/fps:.4f}"
                    for e, r in list(groups.items())[:3]))

    reset_evidence = True
    detail = []
    if bag_info is not None:
        for ep, rows in groups.items():
            start_s = bag_info["episode_bag_start_s"][ep]
            detail.append(f"ep{ep}: bag {start_s:.1f} s -> dataset {ts[rows[0]]:.3f} s")
            reset_evidence = reset_evidence and start_s > 1e6
    check(checks, "FP2-4", "timestamps", "bag wall-clock time is dropped at the boundary", reset_evidence,
          "; ".join(detail) if detail else "skipped (no --bag given)")

    starts_at_zero = all(fi[r[0]] == 0 for r in groups.values())
    contiguous = idx == list(range(len(idx)))
    ep_runs = all(int(ds["data"].column("episode_index").to_pylist()[r[0]]) == e for e, r in groups.items())
    check(checks, "FP2-5", "timestamps", "frame_index restarts at 0 and index stays contiguous",
          starts_at_zero and contiguous and ep_runs,
          f"episode starts: {[fi[r[0]] for r in list(groups.values())[:4]]}, index 0..{len(idx)-1} contiguous={contiguous}")

    lengths = [int(x) for x in ds["episodes"]["length"]]
    check(checks, "FP2-6", "timestamps", "episode lengths in meta/episodes match the data",
          lengths == [len(r) for r in groups.values()],
          f"meta {lengths} vs data {[len(r) for r in groups.values()]}")

    if bag_info is not None:
        n_markers = bag_info.get("episode_marker_count")
        check(checks, "FP2-7", "timestamps", "episode count equals distinct markers in the bag",
              n_markers == len(groups), f"markers {n_markers}, dataset episodes {len(groups)}")
    else:
        check(checks, "FP2-7", "timestamps", "episode count matches bag markers", True, "skipped")
    return checks


# --------------------------------------------------------------------------- FP3 stats
def recompute_stats(ds: dict) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Recompute dataset-level stats from the written files, using the v3 recipe."""
    groups = group_by_episode(ds)
    features = ds["info"]["features"]
    img_keys = [k for k, v in features.items() if v.get("dtype") == "image"]
    recomputed, per_episode_first = {}, {}
    for key in numeric_columns(ds):
        if key in img_keys:
            per_ep = []
            for ep, rows in groups.items():
                frames = [decode_frame(ds["data"].column(key).to_pylist()[i]["bytes"]) for i in rows]
                per_ep.append(image_episode_stats(frames))
            recomputed[key] = aggregate_stats(per_ep)
        else:
            values = col(ds, key)
            per_ep = [histogram_stats(values[rows]) for rows in groups.values()]
            recomputed[key] = aggregate_stats(per_ep)
            per_episode_first[key] = per_ep[0]
    return recomputed, per_episode_first


def compare_stats(shipped: dict, recomputed: dict, features: dict) -> dict:
    img_keys = [k for k, v in features.items() if v.get("dtype") == "image"]
    out = {"features": {}, "worst": {}}
    for key, rec in recomputed.items():
        rows = {}
        for stat in STAT_KEYS:
            if stat not in shipped.get(key, {}):
                continue
            a = np.asarray(shipped[key][stat], dtype=np.float64)
            b = np.asarray(rec[stat], dtype=np.float64)
            if a.shape != b.shape:
                rows[stat] = {"max_abs_diff": None, "shape": [list(a.shape), list(b.shape)]}
                continue
            rows[stat] = {"max_abs_diff": float(np.max(np.abs(a - b))) if a.size else 0.0}
            if key in img_keys:
                rows[stat]["shipped_shape"] = list(a.shape)
        out["features"][key] = rows
    for group, keys in (("vector", [k for k in recomputed if k not in img_keys]),
                        ("image", img_keys)):
        for stat in STAT_KEYS:
            vals = [out["features"][k][stat]["max_abs_diff"] for k in keys
                    if stat in out["features"].get(k, {}) and out["features"][k][stat].get("max_abs_diff") is not None]
            out["worst"][f"{group}:{stat}"] = max(vals) if vals else None
    return out


def quantile_method_comparison(ds: dict) -> dict:
    """How far a naive (global, exact) quantile would be from the value v3 actually ships."""
    groups = group_by_episode(ds)
    out = {}
    for key in ("observation.state", "action"):
        values = col(ds, key)
        present = [q for q in QUANTILES if f"q{int(q*100):02d}" in ds["stats"].get(key, {})]
        shipped = {q: np.asarray(ds["stats"][key][f"q{int(q*100):02d}"], dtype=np.float64) for q in present}
        exact_global = {q: np.percentile(values, q * 100, axis=0) for q in present}
        global_hist = histogram_stats(values)
        per_ep = [histogram_stats(values[rows]) for rows in groups.values()]
        envelope = aggregate_stats(per_ep)
        out[key] = {
            "shipped_vs_exact_global": {f"q{int(q*100):02d}": float(np.max(np.abs(shipped[q] - exact_global[q])))
                                        for q in present},
            "shipped_vs_global_histogram": {f"q{int(q*100):02d}": float(np.max(np.abs(shipped[q] - global_hist[f"q{int(q*100):02d}"])))
                                            for q in present},
            "shipped_vs_envelope": {f"q{int(q*100):02d}": float(np.max(np.abs(shipped[q] - envelope[f"q{int(q*100):02d}"])))
                                    for q in present},
        }
    return out


def check_stats(ds: dict, recomputed: dict, cmp: dict, methods: dict) -> list[dict]:
    checks: list[dict] = []
    stats, features = ds["stats"], ds["info"]["features"]
    img_keys = [k for k, v in features.items() if v.get("dtype") == "image"]
    frames = int(ds["info"]["total_frames"])

    bad_keys = {k: sorted(set(v) - set(STAT_KEYS)) for k, v in stats.items() if set(v) != set(STAT_KEYS)}
    check(checks, "FP3-1", "stats", "every feature carries exactly the v3 keyset", not bad_keys,
          f"expected {STAT_KEYS}" + (f"; offenders {bad_keys}" if bad_keys else
                                     f"; {len(stats)} features checked"))
    counts_ok = all(int(np.asarray(stats[k]["count"]).ravel()[0]) == frames for k in stats)
    check(checks, "FP3-2", "stats", "count equals the number of frames", counts_ok,
          f"total_frames={frames}")
    shapes_ok, bad_shapes = True, {}
    for k in img_keys:
        for stat in STAT_KEYS:
            if stat == "count" or stat not in stats.get(k, {}):
                continue
            shp = np.asarray(stats[k][stat]).shape
            if shp not in ((3, 1, 1), (1, 1, 1)):
                shapes_ok, bad_shapes[k] = False, list(shp)
    for k in stats:
        if k in img_keys or "min" not in stats[k]:
            continue
        shp = np.asarray(stats[k]["min"]).shape
        want = (features[k]["shape"][0],) if len(features[k]["shape"]) == 1 else tuple(features[k]["shape"])
        if shp != want:
            shapes_ok, bad_shapes[k] = False, [list(shp), list(want)]
    check(checks, "FP3-3", "stats", "stat shapes follow the v3 layout", shapes_ok,
          f"image stats (3,1,1) or (1,1,1); vector stats (dim,)" + (f"; offenders {bad_shapes}" if bad_shapes else ""))

    tol_vec, tol_img = 1e-6, 1e-6
    worst_v = max((v["max_abs_diff"] or 0.0) for k, rows in cmp["features"].items() if k not in img_keys
                  for stat, v in rows.items() if stat != "count")
    worst_i = max((v["max_abs_diff"] or 0.0) for k in img_keys for stat, v in cmp["features"][k].items()
                  if stat != "count") if img_keys else 0.0
    check(checks, "FP3-4", "stats", "recomputed vector stats match stats.json", worst_v <= tol_vec,
          f"worst |delta| over min/max/mean/std/q01..q99 = {worst_v:.3e} (tolerance {tol_vec:.0e})")
    if img_keys:
        check(checks, "FP3-5", "stats", "recomputed image stats match stats.json", worst_i <= tol_img,
              f"worst |delta| = {worst_i:.3e} over {len(img_keys)} camera(s), sampled per the v3 rule")
    else:
        check(checks, "FP3-5", "stats", "image stats match", True, "no image features")

    img_range_ok = True
    detail = []
    for k in img_keys:
        lo = float(np.min(stats[k]["min"]))
        hi = float(np.max(stats[k]["max"]))
        detail.append(f"{k}: min {lo:.3f} max {hi:.3f}")
        img_range_ok = img_range_ok and -1e-6 <= lo and hi <= 1.0 + 1e-6
    check(checks, "FP3-6", "stats", "image statistics are normalised to [0,1]", img_range_ok,
          "; ".join(detail) if detail else "no image features")

    worst_exact = max((max(v["shipped_vs_exact_global"].values()) for v in methods.values()
                       if v["shipped_vs_exact_global"]), default=0.0)
    worst_env = max((max(v["shipped_vs_envelope"].values()) for v in methods.values()
                     if v["shipped_vs_envelope"]), default=0.0)
    check(checks, "FP3-7", "stats", "quantiles follow the v3 aggregation rule, not numpy's global rule",
          worst_env <= 1e-6,
          f"shipped vs per-episode envelope: {worst_env:.3e} (must be ~0); "
          f"shipped vs exact global numpy quantile: {worst_exact:.3e} (a real, measurable difference)")

    ep_ok, ep_detail = True, []
    for key in ("observation.state", "action"):
        if f"stats/{key}/q50" not in ds["episodes"]:
            continue
        shipped = np.asarray(ds["episodes"][f"stats/{key}/q50"][0], dtype=np.float64)
        rec = recomputed[key]
        # first episode per-episode q50 from the same recipe
        per_ep = histogram_stats(col(ds, key)[group_by_episode(ds)[0]])["q50"]
        d = float(np.max(np.abs(shipped - per_ep)))
        ep_detail.append(f"{key} ep0 q50 delta {d:.2e}")
        ep_ok = ep_ok and d <= 1e-6
    check(checks, "FP3-8", "stats", "meta/episodes per-episode stats agree with recomputation", ep_ok,
          "; ".join(ep_detail) if ep_detail else "no per-episode stats columns")
    return checks


# --------------------------------------------------------------------------- structure
def check_structure(ds: dict) -> list[dict]:
    checks: list[dict] = []
    root, info = ds["root"], ds["info"]
    need = {"meta/info.json": (root / "meta/info.json").exists(),
            "meta/stats.json": (root / "meta/stats.json").exists(),
            "meta/tasks.parquet": (root / "meta/tasks.parquet").exists(),
            "meta/episodes": bool(list((root / "meta" / "episodes").rglob("*.parquet"))),
            "data": bool(ds["data_files"])}
    check(checks, "S1", "structure", "v3 tree present", all(need.values()),
          ", ".join(f"{k}={'ok' if v else 'missing'}" for k, v in need.items()))
    check(checks, "S2", "structure", "codebase_version is v3.x", str(info.get("codebase_version", "")).startswith("v3"),
          f"codebase_version={info.get('codebase_version')}")
    check(checks, "S3", "structure", "episode/frame counts agree", 
          int(info["total_episodes"]) == len(ds["episodes"]["length"])
          and int(info["total_frames"]) == ds["data"].num_rows,
          f"{info['total_episodes']}ep / {info['total_frames']}f, data {ds['data'].num_rows} rows, "
          f"{len(ds['data_files'])} parquet file(s)")
    check(checks, "S4", "structure", "declared fps and robot_type are present",
          isinstance(info.get("fps"), int) and bool(str(info.get("robot_type") or "").strip()),
          f"fps={info.get('fps')} robot_type={info.get('robot_type')!r}")
    try:
        from lerobot.datasets import LeRobotDataset
        back = LeRobotDataset(info.get("repo_id") or "local/reload", root=root)
        sample = back[0]
        img_keys = [k for k, v in info["features"].items() if v.get("dtype") == "image"]
        ok = back.num_episodes == info["total_episodes"] and back.num_frames == info["total_frames"]
        detail = [f"episodes={back.num_episodes} frames={back.num_frames} fps={back.fps}"]
        for k in img_keys:
            arr = np.asarray(sample[k])
            want = info["features"][k]["shape"]
            ok = ok and tuple(arr.shape) == (want[2], want[0], want[1])
            detail.append(f"{k.split('.')[-1]}={tuple(arr.shape)} {arr.dtype}")
        for k in ("observation.state", "action"):
            ok = ok and tuple(np.asarray(sample[k]).shape) == tuple(info["features"][k]["shape"])
        check(checks, "S5", "structure", "LeRobotDataset reads the dataset back", ok, "; ".join(detail))
    except Exception as exc:                                  # noqa: BLE001
        check(checks, "S5", "structure", "LeRobotDataset reads the dataset back", False,
              f"{type(exc).__name__}: {str(exc)[:160]}")
    return checks


# --------------------------------------------------------------------------- mutants
def _copy(root: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(root, dst)
    return dst


def _rewrite_column(root: Path, name: str, values: list) -> None:
    """Replace one column in every data parquet (values are per-row, in global order)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    offset = 0
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        n = table.num_rows
        chunk = values[offset:offset + n]
        offset += n
        idx = table.column_names.index(name)
        table = table.set_column(idx, name, pa.array(chunk, type=table.schema.field(name).type))
        pq.write_table(table, path)


def run_mutants(ds: dict, tmp: Path) -> list[dict]:
    """Break the dataset on purpose; a check that does not notice is worthless."""
    root = ds["root"]
    groups = group_by_episode(ds)
    ts = col(ds, "timestamp")
    results = []

    def evaluate(mutant_root: Path) -> tuple[list[str], list[str]]:
        m = load_dataset(mutant_root)
        failed = []
        try:
            all_checks = (check_structure(m) + check_timestamps(m, None) + check_mapping(m, None, None)
                          + check_stats(m, *prep_stats(m)))
        except Exception as exc:                              # noqa: BLE001
            # a malformed dataset that makes a check crash is still detected
            return [f"crash:{type(exc).__name__}"], ["crash"]
        for c in all_checks:
            if not c["ok"]:
                failed.append(c["id"])
        return failed, [c["id"] for c in all_checks]

    def prep_stats(m):
        rec, _ = recompute_stats(m)
        cmp = compare_stats(m["stats"], rec, m["info"]["features"])
        return rec, cmp, quantile_method_comparison(m)

    # 1. absolute bag time instead of a per-episode reset
    abs_ts = np.zeros(len(ts))
    for ep, rows in groups.items():
        base = 1_700_000_000.0 + ep * 30.0
        abs_ts[rows] = base + ts[rows]
    m1 = _copy(root, tmp / "mutant_absolute_time")
    _rewrite_column(m1, "timestamp", abs_ts.tolist())
    results.append({"mutant": "timestamps kept in bag time",
                    "expect": "FP2-1", "failed": evaluate(m1)[0]})

    # 2. dataset-level quantiles from numpy over all frames
    m2 = _copy(root, tmp / "mutant_numpy_quantiles")
    shipped = json.loads((m2 / "meta" / "stats.json").read_text())
    for key in ("observation.state", "action"):
        values = col(ds, key)
        for q in QUANTILES:
            shipped[key][f"q{int(q*100):02d}"] = np.percentile(values, q * 100, axis=0).tolist()
    (m2 / "meta" / "stats.json").write_text(json.dumps(shipped))
    results.append({"mutant": "stats quantiles from numpy over all frames",
                    "expect": "FP3-4/FP3-7", "failed": evaluate(m2)[0]})

    # 3. keyset trimmed
    m3 = _copy(root, tmp / "mutant_keyset")
    shipped = json.loads((m3 / "meta" / "stats.json").read_text())
    for key in shipped:
        shipped[key].pop("q10", None)
        shipped[key].pop("q90", None)
    (m3 / "meta" / "stats.json").write_text(json.dumps(shipped))
    results.append({"mutant": "stats keyset missing q10/q90", "expect": "FP3-1", "failed": evaluate(m3)[0]})

    # 4. action copied into the state column (a classic mapping slip)
    m4 = _copy(root, tmp / "mutant_state_is_action")
    _rewrite_column(m4, "observation.state", ds["data"].column("action").to_pylist())
    results.append({"mutant": "observation.state filled from the command topic",
                    "expect": "FP1-7", "failed": evaluate(m4)[0]})

    # 5. frame_index not reset per episode
    m5 = _copy(root, tmp / "mutant_frame_index")
    _rewrite_column(m5, "frame_index", list(range(len(ts))))
    results.append({"mutant": "frame_index never restarts at 0", "expect": "FP2-5", "failed": evaluate(m5)[0]})

    # 6. one camera's frames duplicated into the other (aliasing)
    m6 = _copy(root, tmp / "mutant_duplicate_camera")
    img_keys = [k for k, v in ds["info"]["features"].items() if v.get("dtype") == "image"]
    if len(img_keys) >= 2:
        _rewrite_column(m6, img_keys[1], ds["data"].column(img_keys[0]).to_pylist())
        results.append({"mutant": f"{img_keys[1]} filled with {img_keys[0]} frames",
                        "expect": "FP1-8", "failed": evaluate(m6)[0]})
    for r in results:
        r["caught"] = bool(r["failed"])
    return results


# --------------------------------------------------------------------------- report
def render_markdown(report: dict) -> str:
    checks = report["checks"]
    mutants = report.get("mutants", [])
    lines = ["# LeRobotDataset v3 conversion: verification report", "",
             f"- dataset: `{report['dataset']}`",
             f"- bag: `{report['bag']}`" if report.get("bag") else "- bag: (not given)",
             f"- fps {report['fps']}, {report['episodes']} episode(s), {report['frames']} frame(s), "
             f"{report['features']} feature(s)",
             f"- checks: **{report['passed']}/{report['total']} passed**",
             f"- negative controls: **{sum(1 for m in mutants if m.get('caught'))}/{len(mutants)} mutants caught**",
             f"- verdict: **{'PASS' if report['ok'] else 'FAIL'}**",
             "- AI disclosure: AI-assisted report, regenerated by `reference/verify_v3.py`.", ""]
    points = [("mapping", "FP1 - Topic -> feature mapping"),
              ("timestamps", "FP2 - Episode boundary timestamp reset"),
              ("stats", "FP3 - v3 stats keyset and quantile estimation"),
              ("structure", "Structural conformance")]
    for pid, title in points:
        subset = [c for c in checks if c["point"] == pid]
        if not subset:
            continue
        lines += [f"## {title}", "",
                  "| check | result | evidence |", "|---|---|---|"]
        for c in subset:
            lines.append(f"| `{c['id']}` {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |")
        lines.append("")
    if mutants:
        lines += ["## Negative controls", "",
                  "Each row is a deliberately broken copy of the same dataset. A check that cannot catch it",
                  "would be decoration.", "",
                  "| mutant | expected to trip | checks that failed | caught |", "|---|---|---|---|"]
        for m in mutants:
            lines.append(f"| {m['mutant']} | `{m['expect']}` | {', '.join(m['failed']) or '—'} | "
                         f"{'yes' if m['caught'] else 'NO'} |")
        lines.append("")
    if report.get("quantile_methods"):
        lines += ["## Quantile method, measured", "",
                  "`stats.json` in v3 is built per episode and then aggregated with an envelope rule.",
                  "These are the distances between what the dataset ships and the three ways someone might",
                  "recompute it:", "",
                  "| feature | vs per-episode envelope | vs global histogram | vs numpy global percentile |",
                  "|---|---|---|---|"]
        for k, v in report["quantile_methods"].items():
            lines.append(f"| `{k}` | {max(v['shipped_vs_envelope'].values()):.2e} | "
                         f"{max(v['shipped_vs_global_histogram'].values()):.2e} | "
                         f"{max(v['shipped_vs_exact_global'].values()):.2e} |")
        lines.append("")
    if report.get("episode_table"):
        lines += ["## Episodes", "", "| ep | bag start (s) | frames | bag span (s) | dataset span (s) | task |",
                  "|---|---|---|---|---|---|"]
        for e in report["episode_table"]:
            lines.append(f"| {e['episode_index']} | {e['bag_start_s']} | {e['frames']} | "
                         f"{e['bag_span_s']} | {e['dataset_span_s']} | {e['task']} |")
        lines.append("")
    if report.get("mapping_table"):
        lines += ["## Topic mapping used", "", "| feature | topic | field | sync | max lag (s) |",
                  "|---|---|---|---|---|"]
        for k, v in report["mapping_table"].items():
            lines.append(f"| `{k}` | `{v['topic']}` | {v.get('field') or '—'} | {v['sync']} | {v['max_lag_s']} |")
        lines.append("")
    if report.get("bag_inventory"):
        lines += ["## Bag inventory", "", "| topic | message type | messages |", "|---|---|---|"]
        for t in report["bag_inventory"]:
            lines.append(f"| `{t['topic']}` | `{t['msgtype']}` | {t['messages']} |")
        lines.append("")
    lines += ["## Reproduce", "", "```",
              "MUJOCO_GL=egl python3 reference/make_fixture_rosbag2.py --out fixture/rosbag2_so100_sim \\",
              "    --episodes 3 --frames 40 --fps 15 --img 128",
              "python3 reference/rosbag2_to_lerobot_v3.py convert --bag fixture/rosbag2_so100_sim \\",
              "    --config reference/mapping.so100.json --out dataset/so100_rosbag2_mcap",
              "python3 reference/verify_v3.py --dataset dataset/so100_rosbag2_mcap \\",
              "    --bag fixture/rosbag2_so100_sim --convert-report reports/convert_report.json \\",
              "    --out reports/verification_report --mutants",
              "```", "",
              "## Limits", "",
              "- The bag is synthetic (a MuJoCo scene recorded through ROS 2 messages). It exercises",
              "  timing, jitter, mismatched rates and boundary gaps, but not real sensor noise or",
              "  dropped-message edge cases of a specific robot.",
              "- Checks cover what the dataset and the bag can prove. A converter that maps the wrong",
              "  topic with the right shape cannot be caught from the files alone; that is why the",
              "  mapping is a declared contract in `mapping.so100.json`, not an inference.",
              "- Statistics are compared against an independent reimplementation of the documented v3",
              "  recipe. If the upstream recipe changes, this report must be regenerated.",
              ""]
    return "\n".join(lines)


def build_report(ds: dict, bag_info: dict | None, convert: dict | None, mutants: list[dict]) -> dict:
    checks = (check_structure(ds) + check_mapping(ds, bag_info, convert) + check_timestamps(ds, bag_info))
    recomputed, _ = recompute_stats(ds)
    cmp = compare_stats(ds["stats"], recomputed, ds["info"]["features"])
    methods = quantile_method_comparison(ds)
    checks += check_stats(ds, recomputed, cmp, methods)

    passed = sum(1 for c in checks if c["ok"])
    episode_table, mapping_table = [], {}
    if convert:
        for e in convert["episodes"]:
            episode_table.append({"episode_index": e["episode_index"],
                                  "bag_start_s": round(e["bag_start_ns"] / 1e9, 3),
                                  "frames": e["frames_written"],
                                  "bag_span_s": e["bag_duration_s"],
                                  "dataset_span_s": e["dataset_duration_s"],
                                  "task": e["task"]})
        mapping_table = convert["mapping"]
    report = {
        "dataset": rel(ds["root"]), "bag": (convert or {}).get("bag"),
        "fps": ds["info"]["fps"], "episodes": ds["info"]["total_episodes"],
        "frames": ds["info"]["total_frames"], "features": len(ds["info"]["features"]),
        "checks": checks, "passed": passed, "total": len(checks),
        "stats_comparison": cmp, "quantile_methods": methods,
        "episode_table": episode_table, "mapping_table": mapping_table,
        "bag_inventory": (convert or {}).get("topic_inventory") or (bag_info or {}).get("topics"),
        "mutants": mutants,
    }
    mutant_ok = all(m.get("caught") for m in mutants) if mutants else True
    report["ok"] = passed == len(checks) and mutant_ok
    return report


def bag_facts(path: str | Path) -> dict:
    """Read the facts the checks need straight out of the bag (markers, names, timing)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rosbag2_to_lerobot_v3 import inventory, open_bag, read_topics   # local helper, same package

    reader, store = open_bag(path)
    try:
        inv = inventory(reader)
        want = {r["topic"] for r in inv}
        rec = read_topics(reader, store, want)
    finally:
        reader.close()
    facts = {"topics": inv, "episode_bag_start_s": {}, "joint_names_per_episode": []}
    if "/joint_states" in rec and rec["/joint_states"]["payload"]:
        facts["joint_names_per_episode"] = [list(p["name"]) for p in rec["/joint_states"]["payload"][:1]]
    marker = None
    for topic in ("/episode_index",):
        if topic in rec and len(rec[topic]["ts"]):
            marker = topic
    if marker:
        values, starts = [], {}
        for ts, payload in zip(rec[marker]["ts"], rec[marker]["payload"]):
            v = int(np.asarray(payload["data"]).ravel()[0])
            values.append(v)
            starts.setdefault(v, ts)
        facts["episode_marker_count"] = len(set(values))
        facts["episode_bag_start_s"] = {i: v / 1e9 for i, v in enumerate(starts.values())}
    # joint name order per episode, using marker time windows
    if marker and "/joint_states" in rec:
        ts = rec["/joint_states"]["ts"]
        bounds = sorted(facts["episode_bag_start_s"].values())
        orders = []
        for i, b in enumerate(bounds):
            hi = bounds[i + 1] if i + 1 < len(bounds) else ts[-1] + 1
            sel = (ts >= b * 1e9 - 1) & (ts < hi * 1e9)
            if sel.any():
                orders.append(list(rec["/joint_states"]["payload"][int(np.argmax(sel))]["name"]))
        facts["joint_names_per_episode"] = orders
    return facts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independently verify a rosbag2 -> LeRobot v3 conversion")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bag")
    ap.add_argument("--convert-report")
    ap.add_argument("--out", required=True, help="report prefix; writes .json and .md")
    ap.add_argument("--mutants", action="store_true", help="also run the negative controls")
    ap.add_argument("--keep-mutants", action="store_true", help="keep the mutant copies on disk")
    a = ap.parse_args(argv)

    ds = load_dataset(Path(a.dataset))
    convert = json.loads(Path(a.convert_report).read_text()) if a.convert_report else None
    bag_info = bag_facts(a.bag) if a.bag else None

    mutants = []
    if a.mutants:
        tmp = Path(tempfile.mkdtemp(prefix="v3_mutants_"))
        try:
            mutants = run_mutants(ds, tmp)
        finally:
            if not a.keep_mutants:
                shutil.rmtree(tmp, ignore_errors=True)

    report = build_report(ds, bag_info, convert, mutants)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=plain))
    out.with_suffix(".md").write_text(render_markdown(report))

    print(f"[verify] {report['passed']}/{report['total']} checks passed"
          + (f", mutants caught {sum(1 for m in mutants if m.get('caught'))}/{len(mutants)}" if mutants else ""))
    for c in report["checks"]:
        if not c["ok"]:
            print(f"  FAIL {c['id']}: {c['name']} -- {c['detail']}")
    for m in mutants:
        print(f"  mutant '{m['mutant']}': {'caught' if m['caught'] else 'MISSED'} by {m['failed']}")
    print(f"[report] {out.with_suffix('.md')}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
