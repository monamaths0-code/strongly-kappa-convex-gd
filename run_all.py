"""Run every experiment in the right order and keep a log of each run.

    python run_all.py            # everything (about 4 to 15 minutes, depending on the computer)
    python run_all.py --quick    # skip the two longest scripts (06 and 08)

Logs are written to results/logs/<script>.log.  The run stops at the first failed check.
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results" / "logs"; LOG.mkdir(parents=True, exist_ok=True)
SCRIPTS = sorted((ROOT / "experiments").glob("[0-9][0-9]_*.py"))
LONG = {"06_nonconvex_every_scale.py", "08_interval_proof.py"}

def main():
    if not SCRIPTS:
        sys.exit("no scripts found: the folder experiments/ is missing")
    quick = "--quick" in sys.argv
    t_all = time.time()
    for p in SCRIPTS:
        if quick and p.name in LONG:
            print(f"skip  {p.name}  (--quick)"); continue
        print(f"run   {p.name} ...", end=" ", flush=True); t0 = time.time()
        with open(LOG / (p.stem + ".log"), "w") as fh:
            r = subprocess.run([sys.executable, str(p)], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        print(f"{'ok' if r.returncode == 0 else 'FAILED'}  ({time.time() - t0:.0f} s)", flush=True)
        if r.returncode != 0:
            print(f"see results/logs/{p.stem}.log"); sys.exit(1)
    print(f"all done in {(time.time() - t_all)/60:.1f} minutes; outputs are in results/")

if __name__ == "__main__":
    main()
