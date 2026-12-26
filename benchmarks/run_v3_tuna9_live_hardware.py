#!/usr/bin/env python3
"""
Live Superconducting Hardware Validation on QuTech Tuna-9 (TU Delft / Quantum Inspire).

Zero-confounder, strictly interleaved 8-qubit OXA-MA+CO2 qDRIFT mirror-circuit
(Loschmidt echo) survival benchmark comparing 5 representative 0-CZ encodings from
ha-att-cs:
  - HFCS (Default, seed=42)
  - HATT-Weighted
  - JW-Fiedler
  - HATT (Official)
  - Bravyi-Kitaev

Experimental controls:
  1. Exact same 8 healthy physical transmon qubits {Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q8}
     of Tuna-9 (explicitly excluding TLS-affected Q7 reported by live backend status).
  2. Exact native angle quantization: qDRIFT step angle tau = pi/6 = 6*(pi/36)
     (N_steps = 6, t = 0.3118, Lambda = 5.0384 Ha), avoiding Tuna-9 pi/36 angle
     quantization error.
  3. Identical per-trajectory SABRE routing protocol across all 5 encodings (5 SABRE
     seeds at optimization_level=3 on the healthy 8-qubit subgraph, selecting minimum
     routed CZ and minimum depth as tie-breaker). Because all 5 encodings guarantee
     0-CZ computational-basis reference preparation, per-trajectory physical qubit
     relabeling incurs zero two-qubit state-preparation overhead.
  4. Pre- and post-experiment 5-circuit readout calibration batches
     (|00000000>, |11111111>, |01010101>, |10101010>, |00001111>) measuring exact
     per-qubit assignment fidelities F_i(0), F_i(1) for every healthy qubit, tracking
     temporal readout drift, and validating the independent readout baseline product
     against three measured weight-4 bitstrings.
  5. Strict batch-level interleaving: each trajectory k in 0..K-1 executes all 5
     encodings back-to-back inside a single 5-circuit Tuna-9 batch job (with cyclic
     order rotation across trajectories), eliminating temporal drift confounding.
  6. Exact 9-qubit Statevector noiseless verification (P(|ref_m>) == 1.000000) of
     every compiled circuit BEFORE hardware submission, with explicit barrier
     enforcing mirror CZ == 2 * forward CZ.
  7. Every Quantum Inspire batch_job_id, per-circuit job_id, UTC timestamp, physical
     layout, routed CZ count, circuit depth, raw bitstring counts, readout-normalized
     survival, and paired Wilcoxon / paired t-test statistics are archived to JSON.
"""
import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import t as student_t, wilcoxon
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_quantuminspire import cqasm
from qiskit_quantuminspire.qi_provider import QIProvider

HEALTHY_8Q = [0, 1, 2, 3, 4, 5, 6, 8]  # Excludes TLS-affected Q7
BASIS = ["rx", "ry", "rz", "x", "y", "z", "h", "s", "sdg", "cz"]
METHODS = [
    "HFCS (Default)",
    "HATT-Weighted",
    "JW-Fiedler",
    "HATT (Official)",
    "Bravyi-Kitaev",
]
# 5 calibration bitstrings (MSB = local qubit 7 = phys Q8, LSB = local qubit 0 = phys Q0)
CAL_STATES = [
    ("all_zero", "00000000"),
    ("all_one",  "11111111"),
    ("alt_01",   "01010101"),
    ("alt_10",   "10101010"),
    ("half_1",   "00001111"),
]


def append_pauli_rot(qc: QuantumCircuit, xmask: int, zmask: int, angle: float, n: int = 8) -> None:
    active = [q for q in range(n) if ((xmask >> q) & 1) or ((zmask >> q) & 1)]
    if not active:
        return
    for q in active:
        xb, zb = (xmask >> q) & 1, (zmask >> q) & 1
        if xb and not zb:
            qc.h(q)
        elif xb and zb:
            qc.sdg(q)
            qc.h(q)
    for i in range(len(active) - 1):
        qc.cx(active[i], active[i + 1])
    qc.rz(angle, active[-1])
    for i in range(len(active) - 2, -1, -1):
        qc.cx(active[i], active[i + 1])
    for q in active:
        xb, zb = (xmask >> q) & 1, (zmask >> q) & 1
        if xb and not zb:
            qc.h(q)
        elif xb and zb:
            qc.h(q)
            qc.s(q)


def build_cal_circuit(bitstr_msb: str, name: str) -> QuantumCircuit:
    """Prepare 8-qubit basis state on HEALTHY_8Q with 0 CZ gates and measure."""
    qc9 = QuantumCircuit(9, 8, name=name)
    for loc_i in range(8):
        if bitstr_msb[7 - loc_i] == "1":
            qc9.x(HEALTHY_8Q[loc_i])
    qc9.barrier(HEALTHY_8Q)
    for loc_i, pq in enumerate(HEALTHY_8Q):
        qc9.measure(pq, loc_i)
    return qc9


def build_qdrift_mirror_circuit(
    enc: dict,
    loc_cm: CouplingMap,
    n_steps: int,
    tau: float,
    traj_seed: int,
    name: str,
) -> Tuple[QuantumCircuit, str, List[int], int, int, int]:
    n = 8
    terms = enc["pauli_terms"]
    abs_c = np.array([abs(c) for _, _, c in terms], dtype=float)
    lam = float(np.sum(abs_c))
    probs = abs_c / lam
    rng = np.random.default_rng(traj_seed)
    idxs = rng.choice(len(terms), size=n_steps, p=probs)

    qc_fwd = QuantumCircuit(n)
    for idx in idxs:
        xm, zm, c = terms[int(idx)]
        append_pauli_rot(qc_fwd, xm, zm, tau if c >= 0 else -tau, n)

    # Identical 5-seed SABRE layout & routing across all 5 methods on healthy 8q subgraph
    best_t, best_cz = None, 10**9
    for sd in range(42, 47):
        tc = transpile(
            qc_fwd,
            coupling_map=loc_cm,
            basis_gates=BASIS,
            optimization_level=3,
            seed_transpiler=sd,
        )
        ncz = tc.count_ops().get("cz", 0)
        if ncz < best_cz or (ncz == best_cz and tc.depth() < best_t.depth()):
            best_cz = ncz
            best_t = tc

    # Extract initial virtual -> local physical qubit layout (0..7)
    v2p = best_t.layout.initial_layout.get_virtual_bits()
    init_layout = [0] * n
    for vq, lp in v2p.items():
        if vq._register.name == "q":
            init_layout[vq._index] = lp

    x_phys_loc = sorted(init_layout[q] for q in enc["x_qubits"])
    qc9 = QuantumCircuit(9, 8, name=name)
    for lp in x_phys_loc:
        qc9.x(HEALTHY_8Q[lp])
    qc9.barrier(HEALTHY_8Q)
    for inst in best_t.data:
        if inst.operation.name == "barrier":
            continue
        qargs = [HEALTHY_8Q[best_t.find_bit(q).index] for q in inst.qubits]
        qc9.append(inst.operation, qargs)
    qc9.barrier(HEALTHY_8Q)
    inv_t = best_t.inverse()
    for inst in inv_t.data:
        if inst.operation.name == "barrier":
            continue
        qargs = [HEALTHY_8Q[inv_t.find_bit(q).index] for q in inst.qubits]
        qc9.append(inst.operation, qargs)
    qc9.barrier(HEALTHY_8Q)
    for loc_i, pq in enumerate(HEALTHY_8Q):
        qc9.measure(pq, loc_i)

    target_bits = ["0"] * 8
    for lp in x_phys_loc:
        target_bits[7 - lp] = "1"
    target_str = "".join(target_bits)

    # Exact noiseless 9-qubit Statevector verification == 1.000000
    sv = Statevector.from_instruction(qc9.remove_final_measurements(inplace=False))
    t9 = target_str[0] + "0" + target_str[1:]  # Q7 = 0
    p_exact = float(sv.probabilities_dict().get(t9, 0.0))
    if abs(p_exact - 1.0) > 1e-9:
        raise RuntimeError(f"Statevector check failed on {name}: p_exact={p_exact}, target={t9}")

    mirror_cz = int(qc9.count_ops().get("cz", 0))
    if mirror_cz != 2 * best_cz:
        raise RuntimeError(f"Mirror CZ mismatch on {name}: {mirror_cz} != 2 * {best_cz}")

    # Verify cQASM 3.0 serialization for Tuna-9 succeeds cleanly before hardware submission
    _ = cqasm.dumps(qc9)

    phys_layout = [HEALTHY_8Q[lp] for lp in init_layout]
    return qc9, target_str, phys_layout, int(best_cz), mirror_cz, int(qc9.depth())


def extract_per_qubit_readout(cal_records: List[dict]) -> Dict[str, dict]:
    """Compute per-qubit assignment fidelities F_i(0) and F_i(1) from all_zero and all_one."""
    rec_by_name = {r["label"]: r for r in cal_records}
    c0 = rec_by_name["all_zero"]["full_counts"]
    c1 = rec_by_name["all_one"]["full_counts"]
    tot0 = sum(c0.values())
    tot1 = sum(c1.values())
    f0, f1 = [], []
    for loc_i in range(8):
        pos = 7 - loc_i
        p00 = sum(cnt for bs, cnt in c0.items() if bs[pos] == "0") / tot0
        p11 = sum(cnt for bs, cnt in c1.items() if bs[pos] == "1") / tot1
        f0.append(round(p00, 6))
        f1.append(round(p11, 6))
    return {
        "physical_qubits": HEALTHY_8Q,
        "f0_given_0": f0,
        "f1_given_1": f1,
        "mean_f0": round(float(np.mean(f0)), 5),
        "mean_f1": round(float(np.mean(f1)), 5),
        "all_zero_p_exact": rec_by_name["all_zero"]["p_raw"],
        "all_one_p_exact": rec_by_name["all_one"]["p_raw"],
        "weight4_checks": {
            lbl: {
                "measured": rec_by_name[lbl]["p_raw"],
                "product_predicted": round(
                    float(np.prod([f1[loc_i] if rec_by_name[lbl]["target"][7 - loc_i] == "1" else f0[loc_i] for loc_i in range(8)])),
                    6,
                ),
            }
            for lbl in ["alt_01", "alt_10", "half_1"]
        },
    }


def predict_readout_baseline(target_str: str, f0: List[float], f1: List[float]) -> float:
    prod = 1.0
    for loc_i in range(8):
        prod *= f1[loc_i] if target_str[7 - loc_i] == "1" else f0[loc_i]
    return float(prod)


def paired_stats(a: List[float], b: List[float]) -> dict:
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 0 else float("inf")
    p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1)) if n > 1 and se_d > 0 else 1.0
    t_crit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    try:
        w_res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        p_w = float(w_res.pvalue)
    except Exception:
        p_w = 1.0
    wins = int(np.sum(diff > 0))
    return {
        "n": n,
        "mean_diff": round(mean_d, 5),
        "ci95": [round(mean_d - t_crit * se_d, 5), round(mean_d + t_crit * se_d, 5)],
        "t_stat": round(t_stat, 4),
        "p_paired_t": round(p_t, 6),
        "p_wilcoxon": round(p_w, 6),
        "wins_a_gt_b": wins,
    }


def main():
    parser = argparse.ArgumentParser(description="Run live interleaved 8q OXA-MA+CO2 benchmark on QuTech Tuna-9.")
    parser.add_argument(
        "--encodings-json",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "oxa_8q_encodings.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "reproduced_v3_tuna9_live_hardware.json",
    )
    parser.add_argument("--n-steps", type=int, default=6)
    parser.add_argument("--n-trajs", type=int, default=12)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--batch-timeout", type=float, default=1200.0)
    parser.add_argument("--max-inflight", type=int, default=4, help="Max concurrent batches queued on Tuna-9")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSON")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    enc_all = json.loads(args.encodings_json.read_text())
    tuna9 = QIProvider().get_backend("Tuna-9")
    bt = tuna9.get_backend_type()

    healthy_set = set(HEALTHY_8Q)
    sub_edges = [(u, v) for (u, v) in tuna9.coupling_map.get_edges() if u in healthy_set and v in healthy_set]
    phys_to_loc = {p: i for i, p in enumerate(HEALTHY_8Q)}
    loc_cm = CouplingMap([(phys_to_loc[u], phys_to_loc[v]) for (u, v) in sub_edges])

    # Exact native pi/36 multiple: tau = 6*(pi/36) = pi/6
    tau = math.pi / 6.0
    lam = float(enc_all["encodings"]["HFCS (Default)"]["l1_norm"])
    t_total = args.n_steps * tau / (2.0 * lam)

    print(f"=== Preparing Live Tuna-9 Experiment: OXA-MA+CO2_8q, N_steps={args.n_steps}, K={args.n_trajs}, shots={args.shots} ===", flush=True)
    print(f"    Healthy 8q qubits={HEALTHY_8Q} (excluding TLS Q7) | tau=pi/6 ({tau:.6f} rad) | t={t_total:.4f} | Lambda={lam:.4f}", flush=True)

    # Pre-compile & Statevector-verify ALL K x 5 mirror circuits BEFORE touching hardware!
    traj_batches = []
    for k in range(args.n_trajs):
        rot_methods = METHODS[k % len(METHODS):] + METHODS[:k % len(METHODS)]
        batch_entries = []
        for m in rot_methods:
            short_m = m.split()[0].replace("-", "_")
            qc9, tgt, playout, fcz, mcz, dep = build_qdrift_mirror_circuit(
                enc_all["encodings"][m], loc_cm, args.n_steps, tau, 2000 + k, name=f"t{k}_{short_m}"
            )
            batch_entries.append({
                "method": m,
                "label": m,
                "traj_idx": k,
                "traj_seed": 2000 + k,
                "qc": qc9,
                "target": tgt,
                "phys_layout": playout,
                "fwd_cz": fcz,
                "mirror_cz": mcz,
                "depth": dep,
            })
        traj_batches.append(batch_entries)

    print("\n=== Pre-submission Summary (100% Statevector == 1.000000 & cQASM 3.0 Verified) ===", flush=True)
    for m in METHODS:
        mczs = [e["mirror_cz"] for b in traj_batches for e in b if e["method"] == m]
        deps = [e["depth"] for b in traj_batches for e in b if e["method"] == m]
        est_p = float(np.mean([0.82 * (0.962 ** c) for c in mczs]))
        print(f"  {m:16s} | mirror CZ={np.mean(mczs):5.1f} [{min(mczs):2d}--{max(mczs):2d}] | depth={np.mean(deps):5.1f} | est_P~{est_p:.3f}", flush=True)

    if args.dry_run:
        print("Dry-run complete. Exiting without hardware submission.")
        return

    # Load or initialize checkpoint JSON
    if args.resume and args.out.exists():
        results_doc = json.loads(args.out.read_text())
        print(f"Resuming from checkpoint {args.out}", flush=True)
    else:
        results_doc = {
            "schema_version": "3.5-live-tuna9",
            "backend": "Tuna-9",
            "provider": "QuTech / TU Delft (Quantum Inspire)",
            "backend_status_at_start": str(bt.status),
            "backend_messages": {k: str(v) for k, v in (bt.messages or {}).items()},
            "system": "OXA-MA+CO2_8q",
            "physical_qubits": HEALTHY_8Q,
            "excluded_qubit": 7,
            "exclusion_reason": "Live Tuna-9 TLS defect on Q7 reported by backend status",
            "n_steps": args.n_steps,
            "tau_rad": tau,
            "t_total": round(t_total, 6),
            "lambda_l1": lam,
            "n_trajectories": args.n_trajs,
            "shots_per_circuit": args.shots,
            "methods": METHODS,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "calibration_batches": {},
            "trajectories": [],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results_doc, indent=2))

    # Build ordered batch schedule: cal_pre + K interleaved trajectory batches + cal_post
    def make_cal_entries(tag: str):
        return [
            {
                "method": "calibration",
                "label": lbl,
                "qc": build_cal_circuit(bs, name=f"{tag}_{lbl}"),
                "target": bs,
                "phys_layout": HEALTHY_8Q,
                "fwd_cz": 0,
                "mirror_cz": 0,
                "depth": 2,
            }
            for lbl, bs in CAL_STATES
        ]

    all_batches = [("cal_pre", make_cal_entries("pre"))]
    for k, b_entries in enumerate(traj_batches):
        all_batches.append((f"traj_{k}", b_entries))
    all_batches.append(("cal_post", make_cal_entries("post")))

    done_names = set(results_doc["calibration_batches"].keys()) | {f"traj_{t['traj_idx']}" for t in results_doc["trajectories"]}
    pending_batches = [(bn, ent) for bn, ent in all_batches if bn not in done_names]
    print(f"\n=== Executing {len(pending_batches)} pending 5-circuit batches ({len(pending_batches)*5} circuits x {args.shots} shots) on LIVE Tuna-9 (max_inflight={args.max_inflight}) ===", flush=True)

    inflight = []  # list of (b_name, entries, job, t_sub)

    def collect_oldest():
        b_name, entries, job, t_sub = inflight.pop(0)
        print(f"Waiting for {b_name} (batch_job_id={job.batch_job_id})...", flush=True)
        res = job.result(timeout=args.batch_timeout)
        t_done = datetime.now(timezone.utc).isoformat()
        records = []
        for idx_c, e in enumerate(entries):
            counts = res.get_counts(idx_c)
            tot = int(sum(counts.values()))
            hits = int(counts.get(e["target"], 0))
            p_raw = hits / tot if tot > 0 else 0.0
            top5 = sorted(counts.items(), key=lambda x: -x[1])[:5]
            jid = int(job.circuits_run_data[idx_c].job_id) if job.circuits_run_data[idx_c].job_id is not None else None
            rec = {
                "method": e["method"],
                "label": e["label"],
                "order_in_batch": idx_c,
                "job_id": jid,
                "target": e["target"],
                "phys_layout": e["phys_layout"],
                "fwd_cz": e["fwd_cz"],
                "mirror_cz": e["mirror_cz"],
                "depth": e["depth"],
                "shots": tot,
                "target_hits": hits,
                "p_raw": round(p_raw, 6),
                "top5_counts": [[k_b, int(v_b)] for k_b, v_b in top5],
            }
            if b_name.startswith("cal_"):
                rec["full_counts"] = {k_b: int(v_b) for k_b, v_b in counts.items()}
            records.append(rec)

        summary_str = " | ".join(f"{r['label'].split()[0]}:{r['p_raw']:.3f}({r['mirror_cz']}CZ)" for r in records)
        print(f"  DONE {b_name:9s} [batch {job.batch_job_id}] ({t_done}): {summary_str}", flush=True)

        if b_name.startswith("cal_"):
            results_doc["calibration_batches"][b_name] = {
                "batch_job_id": int(job.batch_job_id),
                "submitted_utc": t_sub,
                "completed_utc": t_done,
                "records": records,
                "per_qubit_readout": extract_per_qubit_readout(records),
            }
        else:
            k_idx = int(b_name.split("_")[1])
            results_doc["trajectories"].append({
                "traj_idx": k_idx,
                "traj_seed": 2000 + k_idx,
                "batch_job_id": int(job.batch_job_id),
                "submitted_utc": t_sub,
                "completed_utc": t_done,
                "records": records,
            })
            results_doc["trajectories"].sort(key=lambda x: x["traj_idx"])
        args.out.write_text(json.dumps(results_doc, indent=2))

    for b_name, entries in pending_batches:
        while len(inflight) >= args.max_inflight:
            collect_oldest()
        qcs = [e["qc"] for e in entries]
        t_sub = datetime.now(timezone.utc).isoformat()
        while True:
            try:
                job = tuna9.run(qcs, shots=args.shots)
                break
            except Exception as exc:
                if inflight:
                    print(f"  Submit backpressure on {b_name} ({exc}); draining oldest batch...", flush=True)
                    collect_oldest()
                else:
                    raise
        inflight.append((b_name, entries, job, t_sub))
        jids = [cd.job_id for cd in job.circuits_run_data]
        print(f"  Queued {b_name:9s} [batch {job.batch_job_id}, jobs {jids}] at {t_sub}", flush=True)

    while inflight:
        collect_oldest()

    # Compute final calibration-averaged per-qubit readout fidelities and statistics
    pre_ro = results_doc["calibration_batches"]["cal_pre"]["per_qubit_readout"]
    post_ro = results_doc["calibration_batches"]["cal_post"]["per_qubit_readout"]
    f0_avg = [0.5 * (pre_ro["f0_given_0"][i] + post_ro["f0_given_0"][i]) for i in range(8)]
    f1_avg = [0.5 * (pre_ro["f1_given_1"][i] + post_ro["f1_given_1"][i]) for i in range(8)]
    results_doc["readout_calibration_average"] = {
        "physical_qubits": HEALTHY_8Q,
        "f0_given_0": [round(x, 6) for x in f0_avg],
        "f1_given_1": [round(x, 6) for x in f1_avg],
        "mean_f0": round(float(np.mean(f0_avg)), 5),
        "mean_f1": round(float(np.mean(f1_avg)), 5),
        "pre_all_zero": pre_ro["all_zero_p_exact"],
        "post_all_zero": post_ro["all_zero_p_exact"],
        "pre_all_one": pre_ro["all_one_p_exact"],
        "post_all_one": post_ro["all_one_p_exact"],
    }

    by_m_raw: Dict[str, List[float]] = {m: [] for m in METHODS}
    by_m_norm: Dict[str, List[float]] = {m: [] for m in METHODS}
    by_m_cz: Dict[str, List[int]] = {m: [] for m in METHODS}
    by_m_dep: Dict[str, List[int]] = {m: [] for m in METHODS}
    for tr in results_doc["trajectories"]:
        rmap = {r["method"]: r for r in tr["records"]}
        for m in METHODS:
            r = rmap[m]
            p_raw = r["p_raw"]
            p0_pred = predict_readout_baseline(r["target"], f0_avg, f1_avg)
            p_norm = p_raw / p0_pred if p0_pred > 0 else 0.0
            r["p0_readout_pred"] = round(p0_pred, 6)
            r["p_norm"] = round(p_norm, 6)
            by_m_raw[m].append(p_raw)
            by_m_norm[m].append(p_norm)
            by_m_cz[m].append(r["mirror_cz"])
            by_m_dep[m].append(r["depth"])

    summary = {}
    for m in METHODS:
        raw_arr = np.array(by_m_raw[m])
        norm_arr = np.array(by_m_norm[m])
        summary[m] = {
            "mirror_cz_mean": round(float(np.mean(by_m_cz[m])), 2),
            "mirror_cz_min": int(min(by_m_cz[m])),
            "mirror_cz_max": int(max(by_m_cz[m])),
            "depth_mean": round(float(np.mean(by_m_dep[m])), 2),
            "p_raw_mean": round(float(np.mean(raw_arr)), 5),
            "p_raw_sd": round(float(np.std(raw_arr, ddof=1)), 5),
            "p_raw_se": round(float(np.std(raw_arr, ddof=1) / math.sqrt(len(raw_arr))), 5),
            "p_norm_mean": round(float(np.mean(norm_arr)), 5),
            "p_norm_sd": round(float(np.std(norm_arr, ddof=1)), 5),
            "p_norm_se": round(float(np.std(norm_arr, ddof=1) / math.sqrt(len(norm_arr))), 5),
        }

    paired_vs_hfcs = {}
    for m in METHODS:
        if m == "HFCS (Default)":
            continue
        paired_vs_hfcs[m] = {
            "raw": paired_stats(by_m_raw["HFCS (Default)"], by_m_raw[m]),
            "readout_normalized": paired_stats(by_m_norm["HFCS (Default)"], by_m_norm[m]),
        }

    results_doc["completed_utc"] = datetime.now(timezone.utc).isoformat()
    results_doc["summary"] = summary
    results_doc["paired_tests_hfcs_vs"] = paired_vs_hfcs
    args.out.write_text(json.dumps(results_doc, indent=2))

    print("\n================ FINAL LIVE TUNA-9 RESULTS ================", flush=True)
    print(f"Readout cal pre  (|0^8>={pre_ro['all_zero_p_exact']:.4f}, |1^8>={pre_ro['all_one_p_exact']:.4f}, mean F0={pre_ro['mean_f0']:.4f}, F1={pre_ro['mean_f1']:.4f})", flush=True)
    print(f"Readout cal post (|0^8>={post_ro['all_zero_p_exact']:.4f}, |1^8>={post_ro['all_one_p_exact']:.4f}, mean F0={post_ro['mean_f0']:.4f}, F1={post_ro['mean_f1']:.4f})", flush=True)
    for m in METHODS:
        s = summary[m]
        print(
            f"  {m:16s} | CZ={s['mirror_cz_mean']:5.1f} [{s['mirror_cz_min']:2d}--{s['mirror_cz_max']:2d}] | "
            f"dep={s['depth_mean']:5.1f} | "
            f"P_raw={s['p_raw_mean']:.4f} ± {s['p_raw_se']:.4f} | "
            f"P_norm={s['p_norm_mean']:.4f} ± {s['p_norm_se']:.4f}",
            flush=True,
        )
    print("\nPaired tests (HFCS vs competitor across K interleaved trajectories):", flush=True)
    for m, st in paired_vs_hfcs.items():
        r_s = st["raw"]
        n_s = st["readout_normalized"]
        print(
            f"  vs {m:15s} | RAW: d={r_s['mean_diff']:+.4f}, p_t={r_s['p_paired_t']:.4g}, p_W={r_s['p_wilcoxon']:.4g}, wins={r_s['wins_a_gt_b']}/{r_s['n']} | "
            f"NORM: d={n_s['mean_diff']:+.4f}, p_t={n_s['p_paired_t']:.4g}, p_W={n_s['p_wilcoxon']:.4g}, wins={n_s['wins_a_gt_b']}/{n_s['n']}",
            flush=True,
        )
    print(f"Saved complete archive to {args.out}", flush=True)


if __name__ == "__main__":
    main()
