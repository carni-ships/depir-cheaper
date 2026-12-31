#!/usr/bin/env python3
"""
Pre-submission verification gate (and optional sweep shard runner) for
DepirCheaper two-server IT-DEPIR submissions.

Checks:
  1. Valid JSON in bounds.json and submission.json.
  2. Matching lowest-terms rational exponent (T, C, U, L) across bounds.json,
     submission.json, and proof.md.
  3. Strict internal gap: A_* < alpha in proof.md (preventing root-projection
     contradictions like N >= A_* m > alpha m).
  4. Exact structural sanity on rates.md §3.9 printed table (row count,
     delimiter format, min X_l == 0, min Y_u >= 0).
  5. Optional sharded sweep mode (--sweep) for GitHub Actions matrix jobs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 55


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"[OK]   {msg}")


def check_manifests(sub_dir: Path) -> tuple[int, int, Decimal]:
    bounds_path = sub_dir / "bounds.json"
    manifest_path = sub_dir / "submission.json"
    if not bounds_path.exists() or not manifest_path.exists():
        fail("Missing bounds.json or submission.json")

    bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    res_map = {}
    for entry in bounds.get("resources", []):
        name = entry["resource"]
        pwr = entry["bound"]["power"]
        res_map[name] = (int(pwr["numerator"]), int(pwr["denominator"]))

    for name in ("T", "C", "U", "L"):
        if name not in res_map:
            fail(f"Resource {name} missing in bounds.json")

    alphas = {res_map[n] for n in ("T", "C", "U", "L")}
    if len(alphas) != 1:
        fail(f"T, C, U, L must share one exponent in bounds.json, got {alphas}")

    num, den = next(iter(alphas))
    if math.gcd(num, den) != 1:
        fail(f"Exponent {num}/{den} is not in lowest terms (gcd={math.gcd(num, den)})")

    alpha_dec = Decimal(num) / Decimal(den)
    if alpha_dec >= Decimal("0.9"):
        fail(f"Exponent {alpha_dec} violates admission cap < 0.9")

    claims = manifest.get("claims", [])
    if len(claims) != 6:
        fail(f"Expected 6 claims in submission.json, found {len(claims)}")

    for idx, expected_frac in enumerate([(num, den), (1, 1), (num, den), (2, 1), (num, den), (num, den)]):
        sc = claims[idx]["score"]
        got = (int(sc["numerator"]), int(sc["denominator"]))
        if got != expected_frac:
            fail(f"Claim {idx} score {got} != bounds.json {expected_frac}")

    ok(f"Manifests valid: alpha = {num}/{den} = {alpha_dec}")
    return num, den, alpha_dec


def check_proof_consistency(sub_dir: Path, num: int, den: int, alpha_dec: Decimal) -> None:
    proof_path = sub_dir / "proof.md"
    if not proof_path.exists():
        fail("Missing proof.md")
    txt = proof_path.read_text(encoding="utf-8")

    frac_pat = rf"(\\frac\{{{num}\}}\{{{den}\}}|{num}/{den})"
    if not re.search(frac_pat, txt):
        fail(f"Fraction {num}/{den} not found in proof.md")

    m_astar = re.search(r"A_\*\s*=\s*([0-9]*\.[0-9]+)", txt)
    if not m_astar:
        fail("Could not find A_*=<decimal> in proof.md")
    a_star = Decimal(m_astar.group(1))
    gap = alpha_dec - a_star
    if gap <= 0:
        fail(f"Strict gap violated: A_* = {a_star} >= alpha = {alpha_dec}")
    ok(f"Strict gap verified: A_* = {a_star} < alpha = {alpha_dec} (gap = {gap:.3e})")

    if "50/K" not in txt:
        fail("Missing eq. (15) margin comparison against 50/K in proof.md")
    ok("proof.md consistency checks passed")


def check_rates_table(sub_dir: Path) -> None:
    rates_path = sub_dir / "rates.md"
    if not rates_path.exists():
        ok("No rates.md present (skipping §3.9 table check)")
        return
    lines = rates_path.read_text(encoding="utf-8").splitlines()
    in_table = False
    rows = 0
    min_y_global = None
    for line in lines:
        if line.startswith("Key R x-values"):
            in_table = True
            continue
        if in_table:
            if line.strip() == "~~~":
                break
            if "|" not in line:
                fail(f"Malformed §3.9 row (missing '|'): {line}")
            left, right = line.split("|", 1)
            lp = left.split()
            rp = right.split()
            if len(lp) < 3 or len(rp) != 4:
                fail(f"Malformed §3.9 row counts: {line}")
            xs = [int(v) for v in lp[2:]]
            ys = [int(v) for v in rp]
            if min(xs) != 0:
                fail(f"Row {lp[0]} has min(X_l) = {min(xs)} != 0")
            if min(ys) < 0:
                fail(f"Row {lp[0]} has negative Y_u = {min(ys)}")
            min_y_global = min(ys) if min_y_global is None else min(min_y_global, min(ys))
            rows += 1
    if rows == 0:
        fail("No §3.9 table rows found in rates.md")
    ok(f"rates.md §3.9 table syntax verified: {rows} rows, global min(Y_u) = {min_y_global}")


def run_sweep_shard(shard: int, num_shards: int, out_path: Path) -> None:
    ln2 = math.log(2.0)

    def h2(x: float) -> float:
        return 0.0 if (x <= 0.0 or x >= 1.0) else -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

    t = 0.17313466
    lam_grid = [0.455 + 0.002 * i for i in range(16)]
    eta_grid = [0.200 + 0.002 * i for i in range(12)]
    v_grid = [2.60 + 0.01 * i for i in range(17)]

    best = (999.0, None)
    checked = 0
    idx = 0
    for lam in lam_grid:
        for eta in eta_grid:
            for v in v_grid:
                if idx % num_shards == shard:
                    m0 = math.exp(v * eta * ln2) + math.exp(-v * eta * ln2)
                    m1 = math.exp(v * (1.0 - eta) * ln2) + math.exp(-v * (1.0 - eta) * ln2)
                    cap_v = 1.0 - h2(lam) + math.log2(1.0 + math.exp(-t * v * ln2))
                    cap_b = lam * math.log2(m1 / m0)
                    w = (cap_v + t * cap_b) / (1.0 + t)
                    q = t * math.log2(m0) + (1.0 + t) * math.log2((1.0 + math.exp(w * ln2)) / 2.0)
                    if q < best[0]:
                        best = (q, {"lam": lam, "eta": eta, "v": v})
                    checked += 1
                idx += 1

    result = {"shard": shard, "num_shards": num_shards, "checked": checked, "best_Q": best[0], "params": best[1]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ok(f"Sweep shard {shard}/{num_shards}: checked {checked} points, best Q = {best[0]:.10f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-dir", type=Path, default=Path("submission"))
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("out/sweep.json"))
    args = ap.parse_args()

    if args.sweep:
        run_sweep_shard(args.shard, args.num_shards, args.out)
        return

    num, den, alpha_dec = check_manifests(args.submission_dir)
    check_proof_consistency(args.submission_dir, num, den, alpha_dec)
    check_rates_table(args.submission_dir)
    print("[PASS] All verification gates passed.")


if __name__ == "__main__":
    main()
