"""
Why does the gaze-anchored partition miss targets, and can the presses recover them safely?
(Noam, 2026-11-29)

For every analysed target r (gaze_time_partition.py, base rule: fixation mean inside the
box) in a set of panels:
  press window = (previous gaze boundary b(r-1) or the previous press if earlier, answer
                 press of r] - like the old trial window (TrialManager._extract_trials),
                 which starts at the first fixation on r, not at a press.
  in_box_in_pw = non-search fixations whose mean is inside r's box and start in the window.
Missed targets are classified:
  never_in_box        - no fixation in r's box anywhere in the panel
  in_box_outside_pw   - fixations in r's box exist, but none in the press window
  in_box_in_pw        - a press-window fixation exists -> a press fallback could recover it;
                        the reason the gaze rule rejected it is recorded (first event that
                        ended the search for b(r)):
       looked_back      - followed by a T of r-1/r-2 before any search or later target
       superseded       - a committed later target (r+1/r+2) came first
       before_prev_bound- the fixation precedes b(r-1) (r was looked at before r-1's boundary)
Certainty check: for targets the gaze rule DID find, does the first press-window fixation
equal the gaze boundary fixation b(r)? High agreement on well-aligned panels = the press
rule picks the same fixation the gaze rule would.

Panels: the 22 inspection panels + 40 random well-aligned panels (>= 80 % on the answered
row, seed 0).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import pipeline_config  # noqa: E402

_DIRECT_MOUNT = "/Volumes/Noam_M"
if os.path.isdir(os.path.join(_DIRECT_MOUNT, "Results", "Behavior", "processing_results")):
    pipeline_config.noam_m_root = lambda: _DIRECT_MOUNT

from sdmt_decomposition import gaze_time_partition as gp  # noqa: E402

OUT_DIR = os.path.join(gp.BASE_OUT, "gaze_partition", "missed_target_diagnosis")
INDEX = os.path.join(gp.BASE_OUT, "gaze_partition", "inspection", "inspection_index.csv")
N_RANDOM_GOOD = 40


def miss_reason(eps, r, pos, horizon, cand_start):
    if cand_start < eps[pos][0]:
        return "before_prev_bound"
    for i in range(pos, len(eps)):
        kind, label = eps[i][2], eps[i][3]
        if eps[i][0] > horizon:
            return "after_horizon"
        if kind != "T" or not (r - gp.NEIGHBOURHOOD <= label <= r + gp.NEIGHBOURHOOD):
            continue
        if label == r and not gp._committed(eps, i):
            return "looked_back"
        if label > r and gp._committed(eps, i):
            return "superseded"
    return "other"


def diagnose(pid, group, panels):
    from participant_gaze_data_manager import ParticipantGazeDataManager
    from trial_manager import TrialManager
    fg = "pwMS" if group == "MS" else group
    mgr = ParticipantGazeDataManager(os.path.join(pipeline_config.main_data_path(), fg, pid),
                                     pipeline_config.main_data_path(), "SDMT", fg)
    rows = []
    for panel, setname in panels:
        ann = pipeline_config.load_annotated_csv(gp.METHOD, fg, pid, panel, date_str=gp.ANNOT_DATE, corrected=True)
        tm = TrialManager(mgr, panel, annotated_data=ann, annotation_method=gp.METHOD)
        eps = gp.build_episodes(tm)
        presses = tm.presses
        tpi = list(range(2, len(presses) - 2))
        targets = [presses[i].idx + gp.ROI_OFFSET for i in tpi]
        extra = [targets[-1] + j for j in range(1, gp.MAX_MERGE + 1)]
        horizons = {r: presses[min(pi + 2, len(presses) - 1)].time for pi, r in zip(tpi, targets)}
        horizons.update({r: presses[-1].time for r in extra})
        bounds = gp.find_boundaries(eps, targets + extra, horizons)
        pos = 0
        for pi, r in zip(tpi, targets):
            # window: from the previous gaze boundary (or the previous press if earlier / none)
            # to r's own answer press - the old trial window (_extract_trials starts it at the
            # first fixation on r, found from the previous trial start)
            lo = min(eps[pos][0], presses[pi].time) if pos else presses[pi].time
            hi = presses[pi + 1].time
            in_box = [e for e in eps if e[2] == "T" and e[3] == r]
            in_pw = [e for e in in_box if lo < e[0] <= hi]
            found = bounds[r] is not None
            row = {"participant": pid, "group": group, "panel": panel, "set": setname, "target_roi": r,
                   "found": found, "n_in_box_panel": len(in_box), "n_in_box_in_pw": len(in_pw)}
            if found:
                b = eps[bounds[r]]
                row["boundary_in_pw"] = lo < b[0] <= hi
                row["first_pw_fix_is_boundary"] = bool(in_pw) and in_pw[0][0] == b[0]
                row["pw_has_fix"] = bool(in_pw)
                # if not identical: how far apart (ms), signed press-rule minus gaze-rule
                row["pw_minus_boundary_ms"] = (in_pw[0][0] - b[0]) / 1000 if in_pw else np.nan
                row["boundary_minus_prev_press_ms"] = (b[0] - presses[pi].time) / 1000
                row["boundary_minus_own_press_ms"] = (b[0] - presses[pi + 1].time) / 1000
                pos = bounds[r]
            else:
                row["category"] = ("never_in_box" if not in_box else
                                   "in_box_outside_pw" if not in_pw else "in_box_in_pw")
                if in_pw:
                    row["reason"] = miss_reason(eps, r, pos, horizons[r], in_pw[0][0])
                    # what follows the candidate: next task-relevant text label or search
                    j = next(k for k, e in enumerate(eps) if e[0] == in_pw[0][0])
                    nxt = next(((e[2], e[3]) for e in eps[j + 1:] if e[2] == "D" or
                                (e[2] == "T" and e[3] != r)), ("end", None))
                    row["next_after_candidate"] = "D" if nxt[0] == "D" else (
                        "end" if nxt[0] == "end" else f"T{nxt[1] - r:+d}")
            rows.append(row)
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    idx = pd.read_csv(INDEX, dtype={"panel": str})
    p = pd.read_csv(os.path.join(gp.BASE_OUT, "gaze_partition", "panel_time_partition.csv"), dtype={"panel": str})
    p = p[~p.set_index(["participant", "panel"]).index.isin(idx.set_index(["participant", "panel"]).index)]
    good = p[p["rowcheck_pct_on_expected_row"] >= 80].sample(N_RANDOM_GOOD, random_state=0)
    jobs = {}
    for r in idx.itertuples():
        jobs.setdefault(r.participant, []).append((r.panel, "inspection"))
    for r in good.itertuples():
        jobs.setdefault(r.participant, []).append((r.panel, "random_good"))
    part = pd.read_csv(os.path.join(gp.CSV_DIR, "participant_features.csv")).set_index("participant")["group"]
    rows = []
    with ProcessPoolExecutor(max_workers=gp.N_WORKERS) as ex:
        for f in [ex.submit(diagnose, pid, part[pid], pl) for pid, pl in jobs.items()]:
            rows += f.result()
    df = pd.DataFrame(rows).merge(
        pd.read_csv(os.path.join(gp.BASE_OUT, "gaze_partition", "panel_time_partition.csv"), dtype={"panel": str})
        [["participant", "panel", "rowcheck_pct_on_expected_row"]], on=["participant", "panel"], how="left",
        validate="m:1")
    df["aligned"] = np.where(df["rowcheck_pct_on_expected_row"] >= 80, ">=80% on answered row", "<80%")
    df.to_csv(os.path.join(OUT_DIR, "missed_target_diagnosis.csv"), index=False)

    pd.set_option("display.width", 250)
    print("panels:", df.groupby("aligned")[["participant", "panel"]].apply(lambda g: len(g.drop_duplicates())).to_dict())
    miss = df[~df["found"]]
    print("\nmissed targets by category (% of missed, per alignment group):")
    print(pd.crosstab(miss["aligned"], miss["category"], margins=True))
    rec = miss[miss["category"] == "in_box_in_pw"]
    print("\nrecoverable-by-press: why the gaze rule rejected them:")
    print(pd.crosstab(rec["aligned"], rec["reason"], margins=True))
    print("\nwhat follows the candidate fixation:")
    print(pd.crosstab(rec["aligned"], rec["next_after_candidate"], margins=True))
    f = df[df["found"]]
    print("\ncertainty check on FOUND targets (press rule vs gaze rule):")
    flags = ["pw_has_fix", "boundary_in_pw", "first_pw_fix_is_boundary"]
    f = f.assign(**{c: f[c].astype(str).eq("True") for c in flags})
    print((100 * f.groupby("aligned")[flags].mean()).round(1).assign(n=f.groupby("aligned").size()))
    diff = f.loc[f["pw_has_fix"] & ~f["first_pw_fix_is_boundary"]]
    print("\nwhen they differ, press-rule fixation minus gaze boundary (ms):")
    print(diff.groupby("aligned")["pw_minus_boundary_ms"].describe(percentiles=[.1, .5, .9]).round(0))
    print("\nlag: gaze boundary b(r) minus the press closing the previous target / r's own answer press (ms):")
    print(f.groupby("aligned")[["boundary_minus_prev_press_ms", "boundary_minus_own_press_ms"]]
          .describe(percentiles=[.1, .5, .9]).T.round(0))
    print("out:", OUT_DIR)


if __name__ == "__main__":
    main()
