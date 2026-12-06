"""Parity: JAX native4d log L vs the NumPy reference on the 2026-11-26 O3a refits.

Same test as native4d_parity_test.py, applied to the fit artifacts in
runs/O3_fits/fits/*.json (schema public-native-redshift-artifact-v1; model in
['fit']). Per fit: 1024 points from the reference integration_bank and 4096
points uniform in a box around the analysis support. Pass: identical support
masks and max |dlogL| < 1e-8 over in-support points. Also checks that all fits
pack, stack and evaluate under the vmapped likelihood.

Run: venv-A/bin/python engine-o3fits/demo/inference/native4d_o3fits_parity.py [FITS_DIR] [OUT_DIR]
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / '20261120-hier-reassess'
FITS_SRC = ROOT / 'fits-o3fits' / 'src'
sys.path[:0] = [str(HERE), str(FITS_SRC)]
import jax, jax.numpy as jnp  # noqa: E402
import native4d_likelihood as N4  # noqa: E402
import native_spin_base_redshift as ref  # noqa: E402

TOL = 1e-8


def main():
    fits_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'runs/O3_fits/fits'
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'runs/O3_fits/validation'
    rng = np.random.default_rng(20261126)
    f = jax.jit(N4.log_likelihood)
    rows = []; worst = 0.0; t0 = time.time(); models = []
    for path in sorted(fits_dir.glob('*.json')):
        art = json.loads(path.read_text()); m = art['fit']; ref.validate_model(m); models.append(m)
        _, _, xb, _ = ref.integration_bank(m, n=1024, seed=int(rng.integers(1 << 30)), grid_size=128)
        s = m['analysis_support']
        lo = np.array([s['mc_min'] * .9, 0.01, -1.0, max(s['z_min'] * .8, 1e-4)])
        hi = np.array([s['mc_max'] * 1.1, 0.25, 1.0, s['z_max'] * 1.2])
        x = np.vstack([xb, lo + (hi - lo) * rng.random((4096, 4))])
        a = ref.log_likelihood_x(x, m)
        b = np.asarray(f(jnp.asarray(x), N4.as_jax(N4.pack_model(m))))
        fa, fb = np.isfinite(a), np.isfinite(b)
        d = np.abs(a[fa & fb] - b[fa & fb])
        r = dict(analysis_id=art['analysis_id'], components=len(m['components']), n_points=len(x), n_in_support=int(fa.sum()),
                 mask_mismatch=int((fa != fb).sum()), max_abs_dlogL=float(d.max()) if d.size else 0.0,
                 max_abs_dlogL_bank=float(np.abs(a[:1024] - b[:1024]).max()),
                 logL_range=f"{a[fa].min():.1f}..{a[fa].max():.1f}" if fa.any() else '')
        rows.append(r); worst = max(worst, r['max_abs_dlogL'])
        print(('FAIL ' if r['mask_mismatch'] or r['max_abs_dlogL'] > TOL else 'ok   ') + json.dumps(r), flush=True)
    # stacked, vmapped evaluation at shared points (as HybridPoissonLikelihood does)
    P = N4.stack_models([N4.pack_model(m) for m in models])
    xs = jnp.asarray(np.column_stack([rng.uniform(5, 60, 512), rng.uniform(.1, .25, 512), rng.uniform(-.5, .5, 512), rng.uniform(.02, 1., 512)]))
    stacked = np.asarray(jax.jit(N4.log_likelihood_events)(xs, P))
    single = np.stack([np.asarray(f(xs, N4.as_jax(N4.pack_model(m)))) for m in models])
    fs = np.isfinite(stacked) & np.isfinite(single)
    stack_ok = bool((np.isfinite(stacked) == np.isfinite(single)).all() and np.max(abs(stacked[fs] - single[fs]), initial=0) < TOL)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'engine_parity.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    summ = dict(engine_branch='reassess-o3fits-20261126 (from reassess-sporc-20261121 @3a540c7)', n_fits=len(rows),
                n_points_total=int(sum(r['n_points'] for r in rows)), n_in_support_total=int(sum(r['n_in_support'] for r in rows)),
                mask_mismatches=int(sum(r['mask_mismatch'] for r in rows)), max_abs_dlogL=worst,
                median_of_per_fit_max=float(np.median([r['max_abs_dlogL'] for r in rows])), tolerance=TOL,
                stacked_vmapped_matches_single=stack_ok, stacked_shape=list(stacked.shape),
                passed=bool(worst < TOL and not any(r['mask_mismatch'] for r in rows) and stack_ok), seconds=time.time() - t0)
    (out / 'engine_parity_summary.json').write_text(json.dumps(summ, indent=1) + '\n')
    print(json.dumps(summ, indent=1))
    return 0 if summ['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
