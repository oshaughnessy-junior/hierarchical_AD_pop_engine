"""Fixed pieces of the event-targeted estimators: log L - log q and geometry per draw.

    prep_targeted.py --tables NPZ --draws DIR --out NPZ
Also prints the channel-C magnitude slopes (chi_eff sd 0.2 for B_c, 0.1 for B_d).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import numpy as np  # noqa: E402
import native9d_targeted as NT  # noqa: E402
import spin9d_samplers as S9  # noqa: E402

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", required=True); ap.add_argument("--draws", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    NT.prepare(a.tables, a.draws, a.out, workers=a.workers)
    z = np.load(a.out)
    v = np.isfinite(z["base"])
    print("draws per event", z["base"].shape[1], "supported fraction min %.3f median %.3f" % (v.mean(1).min(), np.median(v.mean(1))))
    print("C9_SLOPE pl", S9.calibrate_c9_slope(0.2, 4.0, 1.0), "gauss", S9.calibrate_c9_slope(0.1, 6.0, 1.0))


if __name__ == "__main__":
    main()
