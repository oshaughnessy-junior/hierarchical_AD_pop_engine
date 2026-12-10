"""Draw M fit-proposal points per event for the event-targeted estimators (native9d_targeted).

Adapted from gen_parity_points.py: same model restoration and chart configuration, then
runtime.draw_unconditioned(model, M, seed); every row is kept (invalid rows stay NaN).

Original notes:

Run from the fits checkout root with the companion bundle unpacked:

    PYTHONPATH=src:STUBS python gen_parity_points.py --bundle DIR --out DIR

For each of the 267 population events this mirrors population9_evaluate.worker:
it restores the model with its archived distance grid, configures the
producer's chart/correction modules (by one empty evaluation), then draws
from the producer's draw_unconditioned. It writes
  out/models/EVENT.json  reconciled model + evaluator contract
  out/points/EVENT.npy   query rows (validation points, 1000 supported draws,
                         up to 100 unsupported finite draws)
  out/queries.json       the same rows, for `population9_evaluate evaluate`.
Reference values come from the unmodified `population9_evaluate evaluate`.
"""
import argparse
from importlib import import_module
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

N_DRAWS = 8192


def worker(task):
    root, bundle, out, event, row, validation = task
    sys.path.insert(0, str(root / "src"))
    from collection_registry import Collection
    from geometric4_archive import reconcile_distance_endpoints
    from o4b_recovery import CORRECTED_COLLECTION, O4bRecoveryArchive, _inside, restore_external_distance_grid
    import population9_evaluate as pe

    legacy = row["collection"] == pe.OLD_COLLECTION
    if legacy:
        artifact = O4bRecoveryArchive(root, collection=CORRECTED_COLLECTION).artifact(event, **pe.MODEL_POLICY)
        directory = _inside(bundle / "legacy", row["legacy_family"])
        contract = dict(family="legacy-" + row["legacy_family"], chart="source", correction=None,
                        tree_mass_features=[])
        if row["legacy_family"] == "detector":
            contract["chart"] = "detector"   # legacy v4 forward uses log(detector Mc)
    else:
        collection = Collection(root, row["collection"])
        artifact = collection.artifact(event)
        directory = collection.directory / "producer"
        rt = collection.manifest["runtime"]
        contract = dict(family=rt.get("producer_family", "geometric-v4"), chart=rt.get("chart", "source"),
                        correction=rt.get("correction"), tree_mass_features=rt.get("tree_mass_features", []))
    if artifact["upstream_fit_sha256"] != row["fit_sha256"]:
        raise ValueError("fit mismatch " + event)
    sys.path.insert(0, str(directory))
    asset = artifact["external_distance_grid"]
    with TemporaryDirectory() as temp:
        grid_directory = Path(temp)
        shutil.copyfile(_inside(bundle / "grids", asset["sha256"] + ".json"), grid_directory / asset["filename"])
        if legacy:
            model = restore_external_distance_grid(artifact, grid_directory)
            runtime = import_module("geometric_density_v4")
            model = reconcile_distance_endpoints(model, runtime.native.z_to_dl)
            evaluate = runtime.WrappedDensity(model).loglikelihood
        else:
            model = collection.fit(event, grid_directory=grid_directory, **pe.SCOPED_POLICY)
            family = contract["family"]
            runtime = import_module("geometric_density_v4" if family == "geometric-v4" else "geometric_density")

            def evaluate(points):
                return collection.log_likelihood(event, points, grid_directory=grid_directory, **pe.SCOPED_POLICY)
            evaluate(np.empty((0, 9)))      # installs chart/correction adapters
            model = reconcile_distance_endpoints(model, runtime.native.z_to_dl)
        seed = 424242 + int.from_bytes(event.encode()[-4:], "little") % 100000
        draws = runtime.draw_unconditioned(model, N_DRAWS, seed)
    np.save(out / "draws" / (event + ".npy"), np.asarray(draws, float))
    return event, dict(n=len(draws), finite=int(np.isfinite(draws).all(1).sum()),
                       supported=int(runtime.support(np.where(np.isfinite(draws), draws, 0.5), model).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--events", nargs="*")
    ap.add_argument("--cohort", required=True)
    a = ap.parse_args()
    root, bundle, out = a.root.resolve(), a.bundle.resolve(), a.out.resolve()
    (out / "draws").mkdir(parents=True, exist_ok=True)
    index = json.loads((bundle / "index.json").read_text())["events"]
    validation = json.loads((bundle / "validation.json").read_text())
    events = a.events or [l.strip() for l in open(a.cohort) if l.strip()]
    tasks = [(root, bundle, out, e, index[e], validation[e]["points"]) for e in events]
    with get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        summary = dict(pool.imap_unordered(worker, tasks, chunksize=1))
    (out / "draws_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print("events", len(summary), "supported fraction min %.3f" % min(v["supported"] / v["n"] for v in summary.values()))


if __name__ == "__main__":
    main()
