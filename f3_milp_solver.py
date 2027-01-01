#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack

def build_s0_matrix_pm1(d: int) -> np.ndarray:
    n = 1 << d
    idx = np.arange(n, dtype=np.uint32)
    wts = np.array([bin(i).count("1") for i in range(n)], dtype=np.int32)
    q = ((wts * (wts + 1)) // 2) & 1
    rows = np.concatenate(([np.uint32(0)], idx[(q == 0) & (idx != 0)]))
    lut = np.array([bin(i).count("1") & 1 for i in range(n)], dtype=np.int8)
    return np.where(lut[rows[:, None] & idx[None, :]] == 0, 1, -1).astype(np.float64)

def solve_f3_milp(d: int, time_limit: float, ub_k: int | None, shard: int, num_shards: int) -> dict:
    t0 = time.time()
    A = build_s0_matrix_pm1(d)
    m, n = A.shape
    A_sp = csc_matrix(A)
    eq_mat = hstack([A_sp, -A_sp, -3.0 * eye(m, format="csc")], format="csc")
    rhs = np.zeros(m); rhs[0] = 1.0
    mut_mat = hstack([eye(n, format="csc"), eye(n, format="csc"), csc_matrix((n, m))], format="csc")
    mut_lb, mut_ub = np.zeros(n), np.ones(n)
    mut_lb[0] = 1.0
    sb = None
    if num_shards == 8 and d >= 3:
        b1, b2, b4 = shard & 1, (shard >> 1) & 1, (shard >> 2) & 1
        for ci, bv in ((1, b1), (2, b2), (4, b4)):
            mut_lb[ci] = mut_ub[ci] = float(bv)
        sb = {"s1": b1, "s2": b2, "s4": b4}
    rows_l, lb_l, ub_l = [eq_mat, mut_mat], [rhs, mut_lb], [rhs, mut_ub]
    if ub_k is not None:
        rows_l.append(hstack([csc_matrix(np.ones((1, n))), csc_matrix(np.ones((1, n))), csc_matrix((1, m))], format="csc"))
        lb_l.append(np.array([0.0])); ub_l.append(np.array([float(ub_k)]))
    c = np.concatenate([np.ones(n), np.ones(n), np.zeros(m)])
    qb = float(math.ceil((ub_k if ub_k is not None else n) / 3.0))
    res = milp(c=c, constraints=LinearConstraint(vstack(rows_l, format="csc"), np.concatenate(lb_l), np.concatenate(ub_l)),
               integrality=np.ones(2*n+m, dtype=int),
               bounds=Bounds(np.concatenate([np.zeros(2*n), np.full(m, -qb)]), np.concatenate([np.ones(2*n), np.full(m, qb)])),
               options={"time_limit": time_limit})
    w_sol, a_sol, ver = [], [], False
    if res.x is not None:
        xv = np.rint(res.x[:n]).astype(int) - np.rint(res.x[n:2*n]).astype(int)
        nz = np.where(xv != 0)[0]
        w_sol, a_sol = [int(i) for i in nz], [int(xv[i]) for i in nz]
        chk = (A[:, w_sol].astype(int) @ np.array(a_sol, dtype=int)) % 3
        ver = bool(len(w_sol) > 0 and chk[0] == 1 and (chk[1:] == 0).all())
    return {"d": d, "ub_k": ub_k, "shard": shard, "num_shards": num_shards, "shard_branch": sb,
            "status": {0:"OPTIMAL",1:"TIME_LIMIT",2:"INFEASIBLE",3:"UNBOUNDED"}.get(res.status, str(res.status)),
            "elapsed_sec": round(time.time()-t0, 3), "W_size": len(w_sol) or None,
            "exp": round(math.log2(len(w_sol))/d, 6) if w_sol else None, "verified_f3": ver, "W": w_sol or None, "alpha_pm1": a_sol or None}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--ub-k", type=int, default=31)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=2400.0)
    ap.add_argument("--out", type=Path, default=Path("out/f3_milp_shard.json"))
    a = ap.parse_args()
    r = solve_f3_milp(a.d, a.time_limit, a.ub_k, a.shard, a.num_shards)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=2) + "\n")
    print(f"[OK] d={r['d']} ub_k={r['ub_k']} shard={r['shard']}/{r['num_shards']} {r['shard_branch']} -> {r['status']} | |W|={r['W_size']} verified={r['verified_f3']}")
