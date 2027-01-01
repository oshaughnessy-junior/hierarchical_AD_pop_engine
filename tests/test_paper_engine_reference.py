"""The engine must reproduce the cascades frozen at 1059af0 (see reference/paper_engine.py)."""
import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest

HERE = Path(__file__).parent / "reference"
_spec = importlib.util.spec_from_file_location("paper_engine", HERE / "paper_engine.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


@pytest.fixture(scope="module")
def frozen():
    with np.load(HERE / "paper_engine_1059af0.npz") as f:
        return {k: f[k] for k in f.files}


@pytest.mark.parametrize("key", ref.KEYS)
@pytest.mark.parametrize("case", ref.CASES)
def test_matches_frozen_cascade(case, key, frozen):
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        now = ref.simulate(case, key)
    finally:
        jax.config.update("jax_enable_x64", before)
    for name, value in now.items():
        want = frozen[f"{case}/{key}/{name}"]
        assert value.shape == want.shape, name
        np.testing.assert_allclose(value, want, rtol=1e-9, atol=1e-9, err_msg=name)
