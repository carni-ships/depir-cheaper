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
        print(f"[FAIL] Self-test failed: valid toy PIR rejected: {msg}")
        ok_all = False
    else:
        print(f"[PASS] Verified valid toy gadget: {msg}")

    return ok_all


def solve_covering_gadget_milp(m: int, d: int, target_cov: int) -> dict[str, Any]:
    subsets = list(itertools.combinations(range(m), d))
    n_vars = len(subsets)
    pairs = list(itertools.combinations(range(m), 2))
    n_rows = len(pairs)

    a_mat = np.zeros((n_rows, n_vars), dtype=float)
    for col, s in enumerate(subsets):
        s_set = set(s)
        for row, (i, j) in enumerate(pairs):
            if i in s_set and j in s_set:
                a_mat[row, col] = 1.0

    c = np.ones(n_vars, dtype=float)
    constraints = LinearConstraint(a_mat, lb=np.full(n_rows, float(target_cov)), ub=np.full(n_rows, np.inf))
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    res = milp(c=c, constraints=constraints, integrality=integrality, bounds=bounds, options={"time_limit": 20.0})
    if not res.success or res.x is None:
        return {"m": m, "d": d, "target_cov": target_cov, "feasible": False, "status": res.message}

    chosen = [list(subsets[k]) for k in range(n_vars) if res.x[k] > 0.5]
    pair_lb = math.ceil(math.comb(m, 2) * target_cov / max(math.comb(d, 2), 1))
    efficiency = len(chosen) / max(pair_lb, 1)
    norm_exponent_proxy = math.log2(len(chosen) * d) / math.log2(m * target_cov + 1)

    return {
        "m": m,
        "d": d,
        "target_cov": target_cov,
        "feasible": True,
        "num_subsets": len(chosen),
        "pair_lower_bound": pair_lb,
        "efficiency_ratio": round(efficiency, 6),
        "tight_design": len(chosen) == pair_lb,
        "norm_probe_cost": round(norm_exponent_proxy, 6),
        "sample_subsets": chosen[:12],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ILP finite-gadget search & soundness verifier for DepirCheaper")
    ap.add_argument("--self-test", action="store_true", help="Run soundness regression tests and exit")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("out/gadget_shard.json"))
    args = ap.parse_args()

    if args.self_test:
        ok = run_self_test()
        raise SystemExit(0 if ok else 1)

    if not (0 <= args.shard < args.num_shards):
        raise SystemExit(f"Invalid shard {args.shard} for num_shards={args.num_shards}")

    tasks: list[tuple[int, int, int]] = []
    for m in (5, 6, 7, 8, 9):
        for d in (3, 4):
            if d < m:
                for mult in (1, 2):
                    tasks.append((m, d, mult))

    soundness_ok = run_self_test()
    if not soundness_ok:
        raise SystemExit("Aborting search: soundness self-test failed")

    findings: list[dict[str, Any]] = []
    tight_count = 0
    for idx, (m, d, mult) in enumerate(tasks):
        if idx % args.num_shards != args.shard:
            continue
        r = solve_covering_gadget_milp(m, d, mult)
        findings.append(r)
        if r.get("tight_design"):
            tight_count += 1

    out = {
        "shard": args.shard,
        "num_shards": args.num_shards,
        "soundness_self_test": "passed",
        "baseline_ref": {"t": BASELINE_T, "alpha": BASELINE_ALPHA, "Q": BASELINE_Q},
        "tasks_run": len(findings),
        "tight_designs_found": tight_count,
        "findings": findings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Gadget shard {args.shard}/{args.num_shards}: ran {len(findings)} MILP tasks, tight designs = {tight_count} -> {args.out}")


if __name__ == "__main__":
    main()
