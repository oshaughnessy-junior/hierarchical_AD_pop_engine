"""Inputs for the native9d B-series path: event tables (259-event cohort), found
O1-O4b mixture injections, channel-C magnitude scales.

    prep9d.py --parity-dir DIR --mixture HDF --out DIR
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import native9d_population as NP9  # noqa: E402
import spin9d_samplers as S9  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parity-dir", required=True)
    ap.add_argument("--mixture", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    all_events = sorted(f[:-5] for f in os.listdir(os.path.join(a.parity_dir, "models")) if f.endswith(".json"))
    cohort = NP9.cohort_259(all_events)
    with open(os.path.join(a.out, "cohort_259.txt"), "w") as f:
        f.write("\n".join(cohort) + "\n")
    NP9.build_event_tables(os.path.join(a.parity_dir, "models"), os.path.join(a.parity_dir, "points"), cohort,
                           os.path.join(a.out, "native9d_events.npz"))
    print("tables:", len(cohort), "events")
    NP9.extract_found_injections(a.mixture, os.path.join(a.out, "o1o4b_found_polar.npz"))
    d = np.load(os.path.join(a.out, "o1o4b_found_polar.npz"))
    print("injections: %d found of %d; T = %.4f yr; N_gen = %.4g" % (
        len(d["m1"]), int(d["n_events"]), float(d["total_analysis_time"]) / 31557600.0, float(d["total_generated"])))
    lam = {"pl": S9.calibrate_c9_lam(0.2, 4.0, 1.0), "gauss": S9.calibrate_c9_lam(0.1, 6.0, 1.0)}
    json.dump(dict(C9_LAM=lam, AS_G1_KAPPA=S9.AS_G1_KAPPA, cohort=cohort),
              open(os.path.join(a.out, "prep9d.json"), "w"), indent=1)
    print("C9_LAM", lam)


if __name__ == "__main__":
    main()
