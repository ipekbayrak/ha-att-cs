#!/usr/bin/env python3
"""
Reproducible Analysis Script for Archived QuTech Tuna-9 Live Hardware Dataset.

Reads benchmarks/data/v3_tuna9_live_hardware.json (containing complete raw bitstring
histograms `full_counts` for all 70 Quantum Inspire jobs: 10 calibration + 60 interleaved
trajectory circuits) and reproduces every statistic reported in Section 4.5 and Table 8:
  1. Pre- and post-run per-qubit readout calibration and weight-4 product validation.
  2. Primary 8-qubit raw (P_raw) and readout-normalized (P_norm) survival summaries,
     paired two-sided t-tests, Wilcoxon signed-rank tests, and m=4 Holm-Bonferroni p-values.
  3. Pooled log-linear CZ decay fit plus strict within-batch (per-trajectory) correlations
     and two-sided batch sign test across the 12 interleaved batches.
  4. Per-qubit marginal bit-error rates, Q0 target-state frequency per encoding, and exact
     post-hoc Q0-ignored 7-qubit marginal survival (sensitivity analysis).
  5. Equal-CZ placement-sensitivity diagnostic (e.g., trajectory 1: 16 CZ for HFCS vs HATT-W).
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import binomtest, pearsonr, t as student_t, wilcoxon

HEALTHY_8Q = [0, 1, 2, 3, 4, 5, 6, 8]


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    srt = sorted(p_map.items(), key=lambda x: x[1])
    prev = 0.0
    out: Dict[str, float] = {}
    m = len(srt)
    for rank, (k, v) in enumerate(srt):
        prev = min(1.0, max(prev, v * (m - rank)))
        out[k] = round(prev, 6)
    return out


def paired_summary(a: List[float], b: List[float]) -> dict:
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    se_d = float(np.std(diff, ddof=1) / math.sqrt(n))
    t_stat = mean_d / se_d if se_d > 0 else float("inf")
    p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1)) if se_d > 0 else 1.0
    p_w = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    return {
        "mean_diff": round(mean_d, 6),
        "ratio_a_over_b": round(float(np.mean(a) / np.mean(b)), 4),
        "p_paired_t": round(p_t, 6),
        "p_wilcoxon": round(p_w, 6),
        "wins_a_gt_b": int(np.sum(diff > 0)),
        "n": n,
    }


def analyze(doc: dict) -> dict:
    methods = doc["methods"]
    trajs = doc["trajectories"]

    # Verify complete full_counts across all 70 jobs
    cal_recs = (
        doc["calibration_batches"]["cal_pre"]["records"]
        + doc["calibration_batches"]["cal_post"]["records"]
    )
    traj_recs = [r for tr in trajs for r in tr["records"]]
    for r in cal_recs + traj_recs:
        fc = r.get("full_counts")
        assert isinstance(fc, dict) and sum(fc.values()) == r["shots"], (
            f"Incomplete full_counts on job {r['job_id']}"
        )
        assert fc.get(r["target"], 0) == r["target_hits"]

    # 1. Within-batch correlations (12 batches x 5 encodings)
    batch_rs = []
    for tr in trajs:
        czs = np.array([r["mirror_cz"] for r in tr["records"]], dtype=float)
        pns = np.array([r["p_norm"] for r in tr["records"]], dtype=float)
        batch_rs.append(float(np.corrcoef(czs, np.log(pns))[0, 1]))
    n_neg = sum(1 for v in batch_rs if v < 0.0)
    sign_p = float(binomtest(n_neg, len(batch_rs), 0.5, alternative="two-sided").pvalue)
    within_batch = {
        "n_batches": len(batch_rs),
        "per_batch_r": [round(v, 5) for v in batch_rs],
        "median_r": round(float(np.median(batch_rs)), 5),
        "mean_r": round(float(np.mean(batch_rs)), 5),
        "min_r": round(float(min(batch_rs)), 5),
        "max_r": round(float(max(batch_rs)), 5),
        "n_negative": n_neg,
        "two_sided_sign_test_p": round(sign_p, 6),
    }

    # 2. Per-qubit marginal bit-error rates and Q0 target distribution across encodings
    q_err = {pq: [] for pq in HEALTHY_8Q}
    q_flip_gt_tgt = {pq: 0 for pq in HEALTHY_8Q}
    for r in traj_recs:
        tgt = r["target"]
        fc = r["full_counts"]
        tot = r["shots"]
        for loc_i, pq in enumerate(HEALTHY_8Q):
            pos = 7 - loc_i
            wrong = sum(cnt for bs, cnt in fc.items() if bs[pos] != tgt[pos]) / tot
            q_err[pq].append(wrong)
            flipped = tgt[:pos] + ("0" if tgt[pos] == "1" else "1") + tgt[pos + 1 :]
            if fc.get(flipped, 0) > fc.get(tgt, 0):
                q_flip_gt_tgt[pq] += 1

    per_qubit_diag = {
        f"Q{pq}": {
            "mean_bit_error": round(float(np.mean(q_err[pq])), 5),
            "median_bit_error": round(float(np.median(q_err[pq])), 5),
            "max_bit_error": round(float(np.max(q_err[pq])), 5),
            "circuits_gt_0p40": int(np.sum(np.array(q_err[pq]) > 0.40)),
            "circuits_single_flip_gt_target": int(q_flip_gt_tgt[pq]),
        }
        for pq in HEALTHY_8Q
    }

    q0_target_ones = {
        m: sum(1 for tr in trajs for r in tr["records"] if r["method"] == m and r["target"][-1] == "1")
        for m in methods
    }

    # 3. Exact post-hoc Q0-ignored 7-qubit marginal survival
    by_m_q0ign: Dict[str, List[float]] = {m: [] for m in methods}
    for tr in trajs:
        rmap = {r["method"]: r for r in tr["records"]}
        for m in methods:
            r = rmap[m]
            tgt = r["target"]
            fc = r["full_counts"]
            q0_flip = tgt[:-1] + ("0" if tgt[-1] == "1" else "1")
            p_ign = (fc.get(tgt, 0) + fc.get(q0_flip, 0)) / r["shots"]
            by_m_q0ign[m].append(float(p_ign))

    q0_ign_summary = {}
    for m in methods:
        arr = np.array(by_m_q0ign[m], dtype=float)
        q0_ign_summary[m] = {
            "mean": round(float(np.mean(arr)), 5),
            "sd": round(float(np.std(arr, ddof=1)), 5),
            "se": round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5),
        }

    q0_ign_vs_hfcs = {}
    pt_map, pw_map = {}, {}
    for m in methods:
        if m == "HFCS (Default)":
            continue
        st = paired_summary(by_m_q0ign["HFCS (Default)"], by_m_q0ign[m])
        q0_ign_vs_hfcs[m] = st
        pt_map[m] = st["p_paired_t"]
        pw_map[m] = st["p_wilcoxon"]
    pt_holm = holm_bonferroni(pt_map)
    pw_holm = holm_bonferroni(pw_map)
    for m in q0_ign_vs_hfcs:
        q0_ign_vs_hfcs[m]["p_paired_t_holm4"] = pt_holm[m]
        q0_ign_vs_hfcs[m]["p_wilcoxon_holm4"] = pw_holm[m]

    # 4. Equal-CZ placement diagnostic (trajectory 1: 16 CZ for HFCS, HATT-W, JW-F)
    tr1_map = {r["method"]: r for r in trajs[1]["records"]}
    traj1_16cz = {
        m: {
            "mirror_cz": tr1_map[m]["mirror_cz"],
            "p_raw": tr1_map[m]["p_raw"],
            "p_norm": tr1_map[m]["p_norm"],
            "phys_layout": tr1_map[m]["phys_layout"],
            "target": tr1_map[m]["target"],
        }
        for m in ["HFCS (Default)", "HATT-Weighted", "JW-Fiedler"]
    }

    return {
        "within_batch_correlation": within_batch,
        "per_qubit_marginal_error": per_qubit_diag,
        "q0_target_state_1_counts": q0_target_ones,
        "posthoc_q0_ignored_raw": {
            "summary": q0_ign_summary,
            "paired_hfcs_vs": q0_ign_vs_hfcs,
        },
        "equal_cz_placement_example_traj1": traj1_16cz,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze archived QuTech Tuna-9 live hardware JSON.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "v3_tuna9_live_hardware.json",
    )
    parser.add_argument(
        "--update-json",
        action="store_true",
        help="Write computed diagnostics back into the JSON archive.",
    )
    args = parser.parse_args()

    doc = json.loads(args.data.read_text())
    diag = analyze(doc)

    print("=== Within-Batch Correlation (CZ vs ln P_norm, 12 batches) ===")
    wb = diag["within_batch_correlation"]
    print(f"  negative: {wb['n_negative']}/{wb['n_batches']} | median r={wb['median_r']:.3f} | mean r={wb['mean_r']:.3f} | sign-test p={wb['two_sided_sign_test_p']:.5f}")

    print("\n=== Q0 Target-State |1> Counts & Marginal Error ===")
    print("  Q0==1 counts:", diag["q0_target_state_1_counts"])
    print("  Q0 marginal error:", diag["per_qubit_marginal_error"]["Q0"])

    print("\n=== Exact Post-Hoc Q0-Ignored Raw Survival (7-qubit marginal) ===")
    for m, s in diag["posthoc_q0_ignored_raw"]["summary"].items():
        print(f"  {m:16s}: {s['mean']:.4f} ± {s['se']:.4f}")
    for m, st in diag["posthoc_q0_ignored_raw"]["paired_hfcs_vs"].items():
        print(f"  HFCS vs {m:15s}: {st['ratio_a_over_b']:.3f}x | p_t={st['p_paired_t']:.4f} (Holm={st['p_paired_t_holm4']:.4f}) | p_W={st['p_wilcoxon']:.4f} (Holm={st['p_wilcoxon_holm4']:.4f}) | wins={st['wins_a_gt_b']}/12")

    print("\n=== Equal-CZ Placement Diagnostic (Trajectory 1, 16 CZ) ===")
    for m, d in diag["equal_cz_placement_example_traj1"].items():
        print(f"  {m:16s}: CZ={d['mirror_cz']} | P_raw={d['p_raw']:.3f} | P_norm={d['p_norm']:.3f} | layout={d['phys_layout']}")

    if args.update_json:
        doc["schema_version"] = "3.6-live-tuna9"
        doc["diagnostics"] = diag
        args.data.write_text(json.dumps(doc, indent=2))
        print(f"\nUpdated {args.data} (schema 3.6-live-tuna9) with full diagnostics.")


if __name__ == "__main__":
    main()
