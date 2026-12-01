"""
Visual + text inspection of the gaze-anchored partition (Noam, 2026-11-17).

1. Cleaned search sequences per trial (the existing pipeline's trials: press-bounded,
   TrialManager._extract_trials / _add_search_sequance) for panels Noam checks manually.
   Tokens: S<v> = dictionary symbol whose answer is v, N<v> = dictionary digit v,
   '?' = search fixation not in any dictionary ROI.
2. Encode maps: panel image; every analysed target's ROI frame and the fixations assigned
   to it as encode (pre / recheck / post, gaze_time_partition.py) share one colour, a
   different colour per target. Targets the partition never found (absorbed) get a dashed
   black frame. Other text-area fixations are grey, search fixations light orange.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import pipeline_config  # noqa: E402

_DIRECT_MOUNT = "/Volumes/Noam_M"
if os.path.isdir(os.path.join(_DIRECT_MOUNT, "Results", "Behavior", "processing_results")):
    pipeline_config.noam_m_root = lambda: _DIRECT_MOUNT

from sdmt_decomposition import gaze_time_partition as gp  # noqa: E402
from feature_pipeline import demographics_text, annotate_demographics  # noqa: E402

SEQUENCE_PANELS = [("BR152", "a3"), ("BY165", "a3"), ("BY165", "l3"), ("DD328", "0"), ("PT914", "a5")]
TRIAL_COUNT_PANELS = [("BR152", "a3"), ("BY165", "a3"), ("BY165", "l3")]
GOOD_PANELS = [("AG562", "a3"), ("GR946", "0")]
OUT_DIR = os.path.join(gp.BASE_OUT, "gaze_partition", "inspection")
# 12 well-separated colours, cycled so that neighbouring targets always differ
TARGET_COLORS = list(plt.get_cmap("tab10").colors) + ["#000080", "#808000"]


def symbol_token(sym):
    if sym is None:
        return "?"
    return ("S" if sym.type == "symbol" else "N") + str(sym.value)


def sequence_table(tm, pid, panel, score):
    rows = []
    for tr in tm.trials:
        seqs = [" ".join(symbol_token(s) for s in search.cleaned_sequence.values()) or "(empty)"
                for search in tr.searches]
        rows.append({"trial_idx": tr.idx, "target_symbol_answer": tr.triggering_symbol.value,
                     "n_searches": len(tr.searches), "cleaned_sequences": " | ".join(seqs) if seqs else "(no search)"})
    df = pd.DataFrame(rows)
    path = os.path.join(OUT_DIR, f"cleaned_sequences_{pid}_{panel}.csv")
    df.to_csv(path, index=False)
    header = (f"{pid}/{panel}: score S = {score}, presses = {len(tm.presses) - 2} (excluding the 2 synthetic), "
              f"trials = {len(tm.trials)} (S-2 = {score - 2 if pd.notna(score) else 'NA'})")
    return header, df, path


def encode_assignments(tm):
    """Which fixations the partition assigned as encode, per target, plus absorbed targets."""
    eps = gp.build_episodes(tm)
    presses = tm.presses
    trial_press_idx = list(range(2, len(presses) - 2))
    targets = [presses[i].idx + gp.ROI_OFFSET for i in trial_press_idx]
    extra = [targets[-1] + j for j in range(1, gp.MAX_MERGE + 1)]
    horizons = {r: presses[min(pi + 2, len(presses) - 1)].time for pi, r in zip(trial_press_idx, targets)}
    horizons.update({r: presses[-1].time for r in extra})
    bounds = gp.find_boundaries(eps, targets + extra, horizons)
    fix_by_start = {f.start_time: f for f in tm.fixations}
    assigned, absorbed = {}, []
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
        for s, e, kind, label in eps:
            if kind == "T" and label in covered and ws <= s < we:
                assigned[s] = label
    return targets, absorbed, assigned, fix_by_start


def _draw_panel(ax, tm, targets, absorbed, assigned, fix_by_start, title):
    """One encode map: target frames and their assigned fixations share a colour per target."""
    color_of = {r: TARGET_COLORS[i % len(TARGET_COLORS)] for i, r in enumerate(targets)}
    in_search = {id(f) for s in tm.searches for f in s.fixations}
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
    for start, r in assigned.items():
        f = fix_by_start[start]
        d = (f.end_time - f.start_time) / 1000
        ax.scatter(*f.position, s=max(d / 12, 6), color=color_of[r], alpha=0.9, edgecolor="k", lw=0.3)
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


def old_assignments(tm):
    """The existing pipeline's relevant fixations (TrialManager._extract_trials): fixations
    on the trial's target ROI between the previous trial's end and the answer press."""
    targets = [tr.triggering_symbol.idx for tr in tm.trials]
    assigned, absorbed = {}, []
    for tr in tm.trials:
        if not tr.relevant_fixations:
            absorbed.append(tr.triggering_symbol.idx)
        for f in tr.relevant_fixations:
            assigned[f.start_time] = tr.triggering_symbol.idx
    return targets, absorbed, assigned, {f.start_time: f for f in tm.fixations}


def encode_map(tm, pid, group, panel, title_extra, demo, panel_len):
    """OLD relevant fixations | NEW encode fixations, the NEW side with one marker per part
    (circle = before search, square = re-check between searches, triangle = after the last
    search; test_target_capture.draw / run_version 'base' = the canonical partition rule)."""
    from matplotlib.lines import Line2D
    from sdmt_decomposition.test_target_capture import draw, run_version, PART_MARKER
    new = run_version(tm, panel_len, "base")
    old = old_assignments(tm)
    n_found = len(new[0]) - len(new[1])
    n_old = len(old[0]) - len(old[1])
    fig, axes = plt.subplots(1, 2, figsize=(17, 10))
    draw(axes[0], tm, *old[:3], f"OLD relevant fixations (press-bounded window)\n"
         f"targets with >= 1 relevant fixation: {n_old}/{len(old[0])}", parts=False)
    draw(axes[1], tm, *new[:3], f"NEW encode fixations (gaze-anchored partition)\n"
         f"targets found: {n_found}/{len(new[0])} ({100 * len(new[1]) / len(new[0]):.0f}% never found)")
    handles = [Line2D([], [], marker=m, ls="", color="grey", mec="k", label=f"encode {p}")
               for p, m in PART_MARKER.items()]
    handles += [Line2D([], [], marker="x", ls="", color="grey", label="other text fixation"),
                Line2D([], [], marker="o", ls="", color="#f5b97a", label="dictionary search")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"{pid}/{panel} ({group}) - {title_extra}\nframe and marks of one colour = one target; dashed black "
                 f"= target never found; OLD side has no parts (all circles)", fontsize=10)
    annotate_demographics(demo, on_figure=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = os.path.join(OUT_DIR, f"encode_map_old_vs_new_{pid}_{panel}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path, n_found, len(new[0])


def main():
    from participant_gaze_data_manager import ParticipantGazeDataManager
    from trial_manager import TrialManager
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = pd.read_csv(os.path.join(gp.BASE_OUT, "gaze_partition", "panel_time_partition.csv"), dtype={"panel": str})
    part = pd.read_csv(os.path.join(gp.CSV_DIR, "participant_features.csv"))
    excluded = list(summary.loc[summary["excluded_time_partition"], ["participant", "panel"]].itertuples(index=False, name=None))
    wanted = {}
    for pid, pn in excluded + TRIAL_COUNT_PANELS + GOOD_PANELS + SEQUENCE_PANELS:
        wanted.setdefault(pid, set()).add(pn)

    log = []

    with ProcessPoolExecutor(max_workers=gp.N_WORKERS) as ex:
        for res in ex.map(_maps_for_participant, *zip(*[(pid, sorted(pl), part, summary)
                                                        for pid, pl in sorted(wanted.items())])):
            log += res
    pd.DataFrame(log).to_csv(os.path.join(OUT_DIR, "inspection_index.csv"), index=False)
    print("\n" + pd.DataFrame(log).drop(columns="image").round(1).to_string(index=False))
    print("out:", OUT_DIR)


def _maps_for_participant(pid, panels, part, summary):
    from participant_gaze_data_manager import ParticipantGazeDataManager
    from trial_manager import TrialManager
    log = []
    group = part.loc[part["participant"] == pid, "group"].iloc[0]
    fg = "pwMS" if group == "MS" else group
    mgr = ParticipantGazeDataManager(os.path.join(pipeline_config.main_data_path(), fg, pid),
                                     pipeline_config.main_data_path(), "SDMT", fg)
    demo = demographics_text(part[part["participant"] == pid])
    for panel in sorted(panels):
        ann = pipeline_config.load_annotated_csv(gp.METHOD, fg, pid, panel, date_str=gp.ANNOT_DATE, corrected=True)
        tm = TrialManager(mgr, panel, annotated_data=ann, annotation_method=gp.METHOD)
        row = summary[(summary["participant"] == pid) & (summary["panel"] == panel)].iloc[0]
        tag = (f"EXCLUDED ({row['missed_target_pct']:.0f}% of targets never found > "
               f"{gp.MISSED_TARGET_PCT_LIMIT:.0f}%)" if row["excluded_time_partition"] else
               "trial count > S-2" if (pid, panel) in TRIAL_COUNT_PANELS else
               "reference (works well)" if (pid, panel) in GOOD_PANELS else "requested")
        path, n_found, n_t = encode_map(tm, pid, group, panel, tag, demo,
                                        float(ann["t"].max() - ann["t"].min()))
        log.append({"participant": pid, "panel": panel, "tag": tag, "targets_found": n_found, "targets": n_t,
                    "rowcheck_pct_on_expected_row": row["rowcheck_pct_on_expected_row"], "image": path})
    return log


if __name__ == "__main__":
    main()
