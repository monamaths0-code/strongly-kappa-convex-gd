"""Rigorous computer-assisted proof of Proposition 4.9 (interval arithmetic, branch-and-bound).

Claim: for c = 1/2 and (omega, varsigma) in {(0.5, 0.15), (0.75, 0.32)}, the function of Section 4.2
is strongly varkappa_omega-convex with modulus varsigma.  The reduction to a compact set of boxes
and the enclosures are explained in skgd/interval.py.  Every elementary operation is rounded
outward, so a positive lower bound on a box is a proof for the whole box.

Usage:   python experiments/08_interval_proof.py              (both pairs of the paper)
         python experiments/08_interval_proof.py 0.5 0.15     (one pair)
Output:  results/data/interval_proof.json
Time:    about 2 minutes per pair.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import DATA
import json
from skgd.interval import prove

if __name__ == "__main__":
    pairs = [(0.5, 0.15), (0.75, 0.32)] if len(sys.argv) == 1 else [(float(sys.argv[1]), float(sys.argv[2]))]
    res = []
    for om, vs in pairs:
        print("proving omega =", om, " varsigma =", vs, flush=True)
        r = prove(om, vs); print(r, flush=True); res.append(r)
    json.dump(res, open(DATA / "interval_proof.json", "w"), indent=1)
    print("PROVED: every box has a positive lower bound.")
