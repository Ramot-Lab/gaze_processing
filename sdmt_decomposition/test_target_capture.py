"""
Test: can more target fixations be captured, in a logically safe way? (Noam, 2026-11-29)

Compares three versions of the gaze-anchored partition (gaze_time_partition.py) on the
inspection panels (gaze_partition/inspection/inspection_index.csv), without touching the
canonical outputs:

  base  - current rule: a text fixation belongs to target r only if its mean position is
          inside r's ROI box.
  a     - + sample fallback: a text fixation whose mean is in no box is assigned to the
          text ROI that contains most of its samples (Fixation.microsaccades = the
          fixation's own gaze samples). Same rule the pipeline already uses for dictionary
          fixations (TrialManager._add_search_sequance), applied to the text area.
  a+b   - + tolerance margin: a fixation still in no box is tagged as a *margin* fixation
          of the nearest text ROI if its distance to that box's edge is <= 1 deg of visual
          angle. A margin fixation counts only for the target the window is about (as the
          boundary of that target, or as encode of a target the window covers); it never
          counts as a neighbour in the commit test and never overrides another box, so a
          look at another symbol cannot become encoding of the current one.
          1 deg ~ typical accuracy of the tracker; ROI margins of ~1 deg are a common
          convention [REFERENCE NEEDED].

1 deg = 2*atan(0.5/65 cm) -> cm, on the measured screen (0.02745 cm/px) -> px. Viewing
distance is the fixed 65 cm used pipeline-wide.

Outputs (gaze_partition/capture_test/):
  capture_test_summary.csv  - per panel: targets found, encode fixations, encode ms, % of
                              panel inside analysed windows, per version
  capture_map_<pid>_<panel>.png - OLD relevant fixations | NEW base | NEW a+b.
                              Marker = part (o pre, s recheck, ^ post); in a+b, fixations
                              that base missed have a thick red edge.
"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import pipeline_config  # noqa: E402

_DIRECT_MOUNT = "/Volumes/Noam_M"
if os.path.isdir(os.path.join(_DIRECT_MOUNT, "Results", "Behavior", "processing_results")):
    pipeline_config.noam_m_root = lambda: _DIRECT_MOUNT

from constants import SCREEN_WIDTH_CM, SCREEN_SIZE, screenDistance  # noqa: E402
from sdmt_decomposition import gaze_time_partition as gp  # noqa: E402
from sdmt_decomposition.inspect_partition_panels import old_assignments, TARGET_COLORS  # noqa: E402
from feature_pipeline import demographics_text, annotate_demographics  # noqa: E402

CM_PER_PX = SCREEN_WIDTH_CM / SCREEN_SIZE[1]
MARGIN_DEG = 1.0
MARGIN_PX = 2 * math.tan(math.radians(MARGIN_DEG / 2)) * screenDistance * 100 / CM_PER_PX
VERSIONS = ["base", "a", "a+b"]
PART_MARKER = {"pre": "o", "recheck": "s", "post": "^"}
OUT_DIR = os.path.join(gp.BASE_OUT, "gaze_partition", "capture_test")
INDEX = os.path.join(gp.BASE_OUT, "gaze_partition", "inspection", "inspection_index.csv")


# ---------------------------------------------------------------- episodes per version
def _box_distance(roi, x, y):
    cx, cy = roi.center
    dx = max(cx - roi.x_half_left - x, 0, x - (cx + roi.x_half_right))
    dy = max(cy - roi.y_half_up - y, 0, y - (cy + roi.y_half_down))
    return math.hypot(dx, dy)


def build_episodes_v(tm, version):
    """(start, end, kind, label) like gp.build_episodes; kind 'M' = margin fixation of ROI
    `label` (only in a+b). Also returns {start: how} with how in box / samples / margin."""
    in_search = {id(f) for s in tm.searches for f in s.fixations}
    text_rois = [r for r in tm.rois if r.idx >= gp.FIRST_TEXT_ROI_IDX]
    eps = [(s.start_time, s.end_time, "D", None) for s in tm.searches]
    how = {}
    for f in tm.fixations:
        if id(f) in in_search:
            continue
        label = next((r.idx for r in text_rois if r.contains(f.position)), None)
        kind = "T" if label is not None else "O"
        if label is not None:
            how[f.start_time] = "box"
        if label is None and version in ("a", "a+b"):
            counts = {}
            for x, y in f.microsaccades[["x", "y"]].to_numpy():
                r = next((r for r in text_rois if r.contains((x, y))), None)
                if r is not None:
                    counts[r.idx] = counts.get(r.idx, 0) + 1
            if counts:
                label, kind = max(counts, key=counts.get), "T"
                how[f.start_time] = "samples"
        if label is None and version == "a+b":
            d, r = min((_box_distance(r, *f.position), r.idx) for r in text_rois)
            if d <= MARGIN_PX:
                label, kind = r, "M"
                how[f.start_time] = "margin"
        eps.append((f.start_time, f.end_time, kind, label))
    eps.sort(key=lambda e: e[0])
    return eps, how


def find_boundaries_v(eps, targets, horizons):
    """gp.find_boundaries, plus: a margin episode (kind 'M') of r may be b(r). gp._committed
    only looks at kind 'T', so margin episodes never act as neighbours."""
    bounds, pos = {}, 0
    for r in targets:
        found = None
        for i in range(pos, len(eps)):
            kind, label = eps[i][2], eps[i][3]
            if eps[i][0] > horizons[r]:
                break
            if kind not in ("T", "M") or not (r - gp.NEIGHBOURHOOD <= label <= r + gp.NEIGHBOURHOOD):
                continue
            if label == r and gp._committed(eps, i):
                found = i
                break
            if kind == "T" and label > r and gp._committed(eps, i):
                break
        bounds[r] = found
        if found is not None:
            pos = found
    return bounds


def run_version(tm, panel_len, version):
    eps, how = build_episodes_v(tm, version)
    presses = tm.presses
    tpi = list(range(2, len(presses) - 2))
    targets = [presses[i].idx + gp.ROI_OFFSET for i in tpi]
    extra = [targets[-1] + j for j in range(1, gp.MAX_MERGE + 1)] if targets else []
    horizons = {r: presses[min(pi + 2, len(presses) - 1)].time for pi, r in zip(tpi, targets)}
    horizons.update({r: presses[-1].time for r in extra})
    bounds = find_boundaries_v(eps, targets + extra, horizons)

    assigned, absorbed, window_us = {}, [], 0.0
    for r in targets:
        if bounds[r] is None:
            absorbed.append(r)
            continue
        nxt, covered = r + 1, [r]
        while nxt in bounds and bounds[nxt] is None and nxt <= r + gp.MAX_MERGE:
            covered.append(nxt)
            nxt += 1
        if bounds.get(nxt) is None:
            continue
        ws, we = eps[bounds[r]][0], eps[bounds[nxt]][0]
        window_us += we - ws
        inside = [e for e in eps if ws <= e[0] < we]
        searches = [e for e in inside if e[2] == "D"]
        for s, e, kind, label in inside:
            if kind not in ("T", "M") or label not in covered:
                continue
            if not searches or e <= searches[0][0]:
                part = "pre"
            elif s >= searches[-1][1]:
                part = "post"
            else:
                part = "recheck"
            assigned[s] = (label, part, how.get(s, "box"), e - s)
    enc = pd.DataFrame(assigned.values(), columns=["label", "part", "how", "dur"]) if assigned else \
        pd.DataFrame(columns=["label", "part", "how", "dur"])
    stats = {f"targets_found_{version}": len(targets) - len(absorbed),
             f"encode_fix_{version}": len(enc),
             f"encode_s_{version}": enc["dur"].sum() / 1e6,
             f"pct_panel_in_windows_{version}": 100 * window_us / panel_len,
             **{f"encode_s_{p}_{version}": enc.loc[enc.part == p, "dur"].sum() / 1e6 for p in PART_MARKER}}
    if version != "base":
        stats[f"encode_fix_via_samples_{version}"] = int((enc["how"] == "samples").sum())
        stats[f"encode_fix_via_margin_{version}"] = int((enc["how"] == "margin").sum())
    return targets, absorbed, assigned, stats


# ---------------------------------------------------------------- drawing
def draw(ax, tm, targets, absorbed, assigned, title, new_starts=None, parts=True):
    color_of = {r: TARGET_COLORS[i % len(TARGET_COLORS)] for i, r in enumerate(targets)}
    in_search = {id(f) for s in tm.searches for f in s.fixations}
    fix = {f.start_time: f for f in tm.fixations}
    rois = {r.idx: r for r in tm.rois}
    ax.imshow(tm.img_resized)
    for f in tm.fixations:
        if f.start_time in assigned:
            continue
        d = (f.end_time - f.start_time) / 1000
        if id(f) in in_search:
            ax.scatter(*f.position, s=max(d / 25, 2), color="#f5b97a", alpha=0.35, lw=0)
        else:
            ax.scatter(*f.position, s=max(d / 25, 2), color="grey", alpha=0.45, lw=0, marker="x")
    for start, val in assigned.items():
        f = fix[start]
        r, part = (val[0], val[1]) if parts else (val, "pre")
        d = (f.end_time - f.start_time) / 1000
        is_new = new_starts is not None and start in new_starts
        ax.scatter(*f.position, s=max(d / 10, 8), color=color_of[r], marker=PART_MARKER[part], alpha=0.9,
                   edgecolor="red" if is_new else "k", lw=1.6 if is_new else 0.3, zorder=3)
    for r in targets:
        roi = rois.get(r)
        if roi is None:
            continue
        cx, cy = roi.center
        dashed = r in absorbed
        ax.add_patch(Rectangle((cx - roi.x_half_left, cy - roi.y_half_up), roi.x_half_left + roi.x_half_right,
                               roi.y_half_up + roi.y_half_down, fill=False, lw=1.0 if dashed else 1.6,
                               ec="black" if dashed else color_of[r], ls="--" if dashed else "-"))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def process(pid, group, panels, demo):
    from participant_gaze_data_manager import ParticipantGazeDataManager
    from trial_manager import TrialManager
    fg = "pwMS" if group == "MS" else group
    mgr = ParticipantGazeDataManager(os.path.join(pipeline_config.main_data_path(), fg, pid),
                                     pipeline_config.main_data_path(), "SDMT", fg)
    rows = []
    for panel, tag in panels:
        ann = pipeline_config.load_annotated_csv(gp.METHOD, fg, pid, panel, date_str=gp.ANNOT_DATE, corrected=True)
        tm = TrialManager(mgr, panel, annotated_data=ann, annotation_method=gp.METHOD)
        panel_len = float(ann["t"].max() - ann["t"].min())
        res = {v: run_version(tm, panel_len, v) for v in VERSIONS}
        row = {"participant": pid, "group": group, "panel": panel, "tag": tag, "n_targets": len(res["base"][0])}
        for v in VERSIONS:
            row.update(res[v][3])
        rows.append(row)

        old_t, old_abs, old_asg, _ = old_assignments(tm)
        new_starts = set(res["a+b"][2]) - set(res["base"][2])
        fig, axes = plt.subplots(1, 3, figsize=(26, 9))
        draw(axes[0], tm, old_t, old_abs, old_asg, f"OLD relevant fixations (press-bounded)\n"
             f"targets with >= 1 relevant fixation: {len(old_t) - len(old_abs)}/{len(old_t)}", parts=False)
        b, ab = res["base"][3], res["a+b"][3]
        draw(axes[1], tm, *res["base"][:3], f"NEW base (mean position inside box)\n"
             f"targets found {b['targets_found_base']}/{row['n_targets']}, encode fixations {b['encode_fix_base']}")
        draw(axes[2], tm, *res["a+b"][:3], f"NEW a+b (sample fallback + 1 deg margin, current target only)\n"
             f"targets found {ab['targets_found_a+b']}/{row['n_targets']}, encode fixations {ab['encode_fix_a+b']} "
             f"(+{ab['encode_fix_via_samples_a+b']} via samples, +{ab['encode_fix_via_margin_a+b']} via margin)",
             new_starts=new_starts)
        handles = [Line2D([], [], marker=m, ls="", color="grey", mec="k", label=f"encode {p}")
                   for p, m in PART_MARKER.items()]
        handles += [Line2D([], [], marker="o", ls="", color="white", mec="red", mew=1.6,
                           label="caught only by a+b (red edge)"),
                    Line2D([], [], marker="x", ls="", color="grey", label="other text fixation"),
                    Line2D([], [], marker="o", ls="", color="#f5b97a", label="dictionary search")]
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
        fig.suptitle(f"{pid}/{panel} ({group}) - {tag}\none colour = one target (frame + its fixations); dashed black "
                     f"frame = target never found; OLD side has no parts (all circles)", fontsize=11)
        annotate_demographics(demo, on_figure=True)
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(os.path.join(OUT_DIR, f"capture_map_{pid}_{panel}.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    idx = pd.read_csv(INDEX, dtype={"panel": str})
    part = pd.read_csv(os.path.join(gp.CSV_DIR, "participant_features.csv"))
    jobs = []
    for pid, g in idx.groupby("participant"):
        group = part.loc[part["participant"] == pid, "group"].iloc[0]
        jobs.append((pid, group, list(zip(g["panel"], g["tag"])), demographics_text(part[part["participant"] == pid])))
    rows = []
    with ProcessPoolExecutor(max_workers=gp.N_WORKERS) as ex:
        for f in [ex.submit(process, *j) for j in jobs]:
            rows += f.result()
    df = pd.DataFrame(rows).merge(idx[["participant", "panel", "rowcheck_pct_on_expected_row"]],
                                  on=["participant", "panel"], how="left", validate="1:1")
    df.to_csv(os.path.join(OUT_DIR, "capture_test_summary.csv"), index=False)
    cols = ["participant", "panel", "tag", "n_targets"] + [f"targets_found_{v}" for v in VERSIONS] + \
           [f"encode_fix_{v}" for v in VERSIONS] + ["encode_fix_via_samples_a+b", "encode_fix_via_margin_a+b"] + \
           [f"pct_panel_in_windows_{v}" for v in VERSIONS]
    pd.set_option("display.width", 300)
    print(f"margin = {MARGIN_DEG} deg = {MARGIN_PX:.1f} px")
    print(df[cols].round(1).to_string(index=False))
    print("out:", OUT_DIR)


if __name__ == "__main__":
    main()
