"""Throughput of the stacked 9D likelihood: E events x N shared points, value and gradient."""
import json, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native9d_likelihood as N9  # noqa: E402

d = Path(sys.argv[1]); E = int(sys.argv[2]); N = int(sys.argv[3])
names = sorted(p.stem for p in (d / "models").glob("*.json"))[:E]
packed = []
for ev in names:
    r = json.loads((d / "models" / (ev + ".json")).read_text())
    packed.append(N9.pack_model(r["model"], r["contract"]))
S = N9.stack_models(packed)
x = jnp.asarray(np.load(d / "points" / (names[0] + ".npy"))[8:8 + N])
f = jax.jit(N9.log_likelihood_events)
g = jax.jit(jax.grad(lambda x, S: jnp.sum(jnp.where(jnp.isfinite(v := N9.log_likelihood_events(x, S)), v, 0.))))
for name, fn in (("value", f), ("grad", g)):
    t = time.time(); jax.block_until_ready(fn(x, S)); c = time.time() - t
    t = time.time(); jax.block_until_ready(fn(x, S)); r = time.time() - t
    print("%-5s E=%d N=%d compile+run %.1fs  run %.2fs  %.2e s per event-point" % (name, E, N, c, r, r / (E * N)))
