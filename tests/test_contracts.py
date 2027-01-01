"""The shared atom contract accepts valid atoms and rejects each broken rule."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from hierarchical_ad_pop_engine.contracts import (
    EnvBatch, MergerAtoms, check_atoms, flatten,
)


def _env():
    o = jnp.ones(2)
    return EnvBatch(v_esc=300.0 * o, n_bh=100.0 * o, log_rate_const=0.0 * o, log_q=0.0 * o)


def _atoms():
    o = jnp.ones((2, 3))
    return MergerAtoms(
        m1=30.0 * o, m2=20.0 * o, chi1=0.1 * o, chi2=0.1 * o, gen1=o, gen2=o, age=o,
        log_w=jnp.array([[0.0, 0.0, -jnp.inf]] * 2),
        env_index=jnp.array([[0] * 3, [1] * 3]),
    )


def test_valid_atoms_pass_and_flatten():
    check_atoms(_atoms(), _env())
    flat = flatten(_atoms())
    assert flat.m1.shape == (6,)
    assert flat.env_index.tolist() == [0, 0, 0, 1, 1, 1]
    check_atoms(flat, _env())


@pytest.mark.parametrize("field, value", [
    ("m2", 40.0), ("age", -1.0), ("env_index", 2), ("log_w", jnp.nan),
    ("chi1", jnp.nan), ("cos_tilt1", 0.5),
])
def test_broken_atoms_are_rejected(field, value):
    with pytest.raises(ValueError):
        check_atoms(replace(_atoms(), **{field: jnp.full((2, 3), value)}), _env())


def test_atoms_without_a_clock_need_zero_age():
    with pytest.raises(ValueError):
        check_atoms(replace(_atoms(), has_clock=False), _env())
    check_atoms(replace(_atoms(), has_clock=False, age=jnp.zeros((2, 3))), _env())


def test_padding_keeps_gradients_finite():
    def total(scale):
        a = flatten(_atoms())
        return jax.nn.logsumexp(a.log_w + jnp.log(scale * a.m1))

    assert jnp.isclose(jax.grad(total)(1.0), 1.0)


def test_environment_indices_and_batch_shape():
    a = _atoms()
    with pytest.raises(ValueError, match="integer"):
        check_atoms(replace(a, env_index=a.env_index + 0.5), _env())
    for malformed in (jax.tree.map(lambda x: x.T, a), jax.tree.map(lambda x: x[..., None], a)):
        with pytest.raises(ValueError, match="atom arrays"):
            check_atoms(malformed, _env())
