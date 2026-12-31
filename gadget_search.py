#!/usr/bin/env python3
"""
Sharded ILP finite-gadget search harness & automated soundness verifier
for two-server IT-DEPIR (DepirCheaper).

Uses only Python stdlib + numpy + scipy (HiGHS via scipy.optimize.milp).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

BASELINE_T = 0.17313466
BASELINE_ALPHA = 0.77368573
BASELINE_Q = 0.68662486047


def check_eq1_graph_read_accounting(
    p: float,
    e: float,
    t: float = BASELINE_T,
    tol: float = 1e-12,
) -> tuple[bool, float, str]:
    if not (0.0 <= p <= 1.0):
        return False, float("inf"), f"Invalid p={p}; must be in [0, 1]"
    excess = (1.0 - t) * (1.0 - p) * e
    if excess > tol:
        return (
            False,
            excess,
            f"eq. (1) violation: Band M excess = +{excess:.6f} (p={p}, e={e}, t={t})",
        )
    return True, excess, "eq. (1) graph-read accounting OK"


def check_eq5_non_branching(partner_query_by_target: dict[tuple[int, int], int]) -> tuple[bool, str]:
    by_q: dict[int, set[int]] = {}
    for (_i, q), h_code in partner_query_by_target.items():
        by_q.setdefault(q, set()).add(h_code)
    leaks = {q: sorted(vals) for q, vals in by_q.items() if len(vals) > 1}
    if leaks:
        sample_q = next(iter(leaks))
        return (
            False,
            f"eq. (5) privacy leak: partner query branches on target i at q={sample_q} (codes={leaks[sample_q]})",
        )
    return True, "eq. (5) non-branching privacy OK"


def check_xor_gadget_soundness(
    n: int,
    q0_by_i: list[list[tuple[int, ...]]],
    q1_by_i: list[list[tuple[int, ...]]],
) -> tuple[bool, str]:
    if len(q0_by_i) != n or len(q1_by_i) != n:
        return False, "Query lists must have length n"

    num_r = len(q0_by_i[0])
    if num_r == 0:
        return False, "Empty randomness space"

    for i in range(n):
        if len(q0_by_i[i]) != num_r or len(q1_by_i[i]) != num_r:
            return False, f"Inconsistent randomness count for target i={i}"
        for r in range(num_r):
            acc = 0
            for idx in q0_by_i[i][r]:
                acc ^= 1 << idx
            for idx in q1_by_i[i][r]:
                acc ^= 1 << idx
            if acc != (1 << i):
                return (
                    False,
                    f"Correctness failure at i={i}, r={r}: recovered mask {bin(acc)} != {bin(1 << i)}",
                )

    for s_name, table in (("server0", q0_by_i), ("server1", q1_by_i)):
        ref = sorted(tuple(sorted(x)) for x in table[0])
        for i in range(1, n):
            cur = sorted(tuple(sorted(x)) for x in table[i])
            if cur != ref:
                return False, f"Privacy failure on {s_name}: marginal at i={i} differs from i=0"

    return True, f"XOR gadget sound: n={n}, |R|={num_r}, Pr[correct]=1, 1-server uniform"


def run_self_test() -> bool:
    ok_all = True

    passed, _excess, msg = check_eq1_graph_read_accounting(p=0.9, e=0.08)
    if passed:
        print("[FAIL] Self-test failed: Band M bug was NOT caught!")
        ok_all = False
    else:
        print(f"[PASS] Caught Band M regression: {msg}")

    passed, _excess, msg = check_eq1_graph_read_accounting(p=1.0, e=0.08)
    if not passed:
        print(f"[FAIL] Self-test failed: valid p=1.0 rejected: {msg}")
        ok_all = False
    else:
        print(f"[PASS] Accepted valid p=1.0: {msg}")

    leaky = {(0, 1): 10, (1, 1): 11, (0, 2): 20, (1, 2): 20}
    passed, msg = check_eq5_non_branching(leaky)
    if passed:
        print("[FAIL] Self-test failed: eq. (5) H_n leak was NOT caught!")
        ok_all = False
    else:
        print(f"[PASS] Caught eq. (5) regression: {msg}")

    q0 = [[(), (0, 1), (0,), (1,)], [(), (0, 1), (0,), (1,)]]
    q1 = [[(0,), (1,), (), (0, 1)], [(1,), (0,), (0, 1), ()]]
    passed, msg = check_xor_gadget_soundness(2, q0, q1)
    if not passed:
        print("[FAIL] Self-test failed: valid toy PIR rejected: {msg}")
        ok_all = False
    else:
        print(f"[PASS] Verified valid toy gadget: {msg}")

    return ok_all


def solve_covering_gadget_milp(
    m: int,
    d: int,
    target_cov: int,
    mixed: bool = False,
    time_limit: float = 15.0,
) -> dict[str, Any]:
    if mixed and d >= 4:
        subsets = list(itertools.combinations(range(m), d)) + list(itertools.combinations(range(m), d - 1))
        obj_weights = np.array([float(len(s)) for s in subsets], dtype=float)
    else:
        subsets = list(itertools.combinations(range(m), d))
        obj_weights = np.ones(len(subsets), dtype=float)

    n_vars = len(subsets)
    pairs = list(itertools.combinations(range(m), 2))
    n_rows = len(pairs)

    a_mat = np.zeros((n_rows, n_vars), dtype=float)
    pair_idx = {p: r for r, p in enumerate(pairs)}
    for col, s in enumerate(subsets):
        for p in itertools.combinations(s, 2):
            a_mat[pair_idx[p], col] = 1.0

    constraints = LinearConstraint(
        a_mat,
        lb=np.full(n_rows, float(target_cov)),
        ub=np.full(n_rows, np.inf),
    )
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    res = milp(
        c=obj_weights,
        constraints=constraints,
        integrality=integrality,
        bounds=bounds,
        options={"time_limit": time_limit},
    )
    if not res.success or res.x is None:
        return {
            "m": m,
            "d": d,
            "target_cov": target_cov,
            "mixed": mixed,
            "feasible": False,
            "status": str(res.message),
        }

    chosen = [list(subsets[k]) for k in range(n_vars) if res.x[k] > 0.5]
    total_probes = sum(len(s) for s in chosen)
    pair_lb = math.ceil(math.comb(m, 2) * target_cov / max(math.comb(d, 2), 1))
    efficiency = len(chosen) / max(pair_lb, 1)
    probes_per_pair = total_probes / max(n_rows * target_cov, 1)
    theory_min_ppp = 2.0 / max(d - 1, 1)

    return {
        "m": m,
        "d": d,
        "target_cov": target_cov,
        "mixed": mixed,
        "feasible": True,
        "optimal": res.status == 0,
        "num_subsets": len(chosen),
        "total_probes": total_probes,
        "pair_lower_bound": pair_lb,
        "efficiency_ratio": round(efficiency, 6),
        "tight_design": (not mixed) and (len(chosen) == pair_lb),
        "probes_per_pair": round(probes_per_pair, 6),
        "theory_min_probes_per_pair": round(theory_min_ppp, 6),
        "gap_to_theory": round(probes_per_pair - theory_min_ppp, 6),
        "sample_subsets": chosen[:10],
    }


def build_task_list() -> list[tuple[int, int, int, bool]]:
    tasks: list[tuple[int, int, int, bool]] = []
    for m in range(5, 15):
        for d in (3, 4, 5):
            if d >= m or math.comb(m, d) > 1001:
                continue
            for mult in (1, 2):
                tasks.append((m, d, mult, False))
                if d >= 4 and (math.comb(m, d) + math.comb(m, d - 1)) <= 1001:
                    tasks.append((m, d, mult, True))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Expanded ILP finite-gadget search & soundness verifier")
    ap.add_argument("--self-test", action="store_true", help="Run soundness regression tests and exit")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=15.0)
    ap.add_argument("--out", type=Path, default=Path("out/gadget_shard.json"))
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(0 if run_self_test() else 1)

    if not (0 <= args.shard < args.num_shards):
        raise SystemExit(f"Invalid shard {args.shard} for num_shards={args.num_shards}")

    if not run_self_test():
        raise SystemExit("Aborting search: soundness self-test failed")

    tasks = build_task_list()
    findings: list[dict[str, Any]] = []
    tight_count = 0
    best_ppp: dict[str, Any] | None = None

    for idx, (m, d, mult, mixed) in enumerate(tasks):
        if idx % args.num_shards != args.shard:
            continue
        r = solve_covering_gadget_milp(m, d, mult, mixed=mixed, time_limit=args.time_limit)
        findings.append(r)
        if r.get("tight_design"):
            tight_count += 1
        if r.get("feasible"):
            if best_ppp is None or r["probes_per_pair"] < best_ppp["probes_per_pair"]:
                best_ppp = {
                    "m": m,
                    "d": d,
                    "target_cov": mult,
                    "mixed": mixed,
                    "probes_per_pair": r["probes_per_pair"],
                    "gap_to_theory": r["gap_to_theory"],
                    "num_subsets": r["num_subsets"],
                }

    out = {
        "shard": args.shard,
        "num_shards": args.num_shards,
        "total_tasks_global": len(tasks),
        "soundness_self_test": "passed",
        "baseline_ref": {"t": BASELINE_T, "alpha": BASELINE_ALPHA, "Q": BASELINE_Q},
        "tasks_run": len(findings),
        "tight_designs_found": tight_count,
        "best_probes_per_pair": best_ppp,
        "findings": findings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Gadget shard {args.shard}/{args.num_shards}: ran {len(findings)}/{len(tasks)} MILP tasks, "
        f"tight={tight_count}, best_ppp={best_ppp['probes_per_pair'] if best_ppp else None} -> {args.out}"
    )


if __name__ == "__main__":
    main()
