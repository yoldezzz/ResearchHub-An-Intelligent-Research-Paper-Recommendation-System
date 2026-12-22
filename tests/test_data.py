import numpy as np
import pytest
from scipy import sparse

from researchhub import config, data
from researchhub.text import clean_text, is_admin_tag, looks_english, normalize_tag


def test_clean_text():
    assert clean_text(r"Barab\{\'a\}si, N. \& Wagner") == "Barab\u00e1si, N. & Wagner"
    assert clean_text(r"M\"{u}ller <i>E. coli</i> &lt;p&gt;x") == "M\u00fcller E. coli x"
    assert clean_text("p<a and b>c") == "p<a and b>c"
    assert clean_text('see <a href="x">here</a>') == "see here"
    assert clean_text("caf\u00c3\u00a9 it\u00e2\u20ac\u2122s") == "caf\u00e9 it\u2019s"
    assert clean_text("caf\u00e9 \u00c5ngstr\u00f6m") == "caf\u00e9 \u00c5ngstr\u00f6m"


def test_language_and_tags():
    assert looks_english("We show that the model is better in a set of tasks")
    assert not looks_english("Dieses sehr umfassende Werk beinhaltet wichtige Aspekte")
    assert normalize_tag("Gene-Expression ") == "gene_expression"
    assert is_admin_tag("file_import_09_04_28") and is_admin_tag("to_read")
    assert not is_admin_tag("importance") and not is_admin_tag("reading")


@pytest.fixture(scope="module")
def x():
    rng = np.random.default_rng(0)
    return sparse.csr_matrix((rng.random((50, 200)) < 0.15).astype(np.float32))


def _check(x, parts):
    train, val, test = parts
    assert abs(train + val + test - x).nnz == 0          # nothing lost or invented
    for a, b in ((train, val), (train, test), (val, test)):
        assert a.multiply(b).nnz == 0                    # no leakage
    for p in parts:
        assert np.diff(p.indptr).min() >= 1              # every user is evaluable


def test_split_synthetic(x):
    _check(x, data.split_per_user(x))
    a, b = data.split_per_user(x), data.split_per_user(x)
    assert all((p != q).nnz == 0 for p, q in zip(a, b))  # reproducible


@pytest.mark.skipif(not (config.PROCESSED / "test.npz").exists(), reason="run preprocess.py")
def test_saved_split():
    load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz")
    x = load("interactions")
    assert x.shape == (5551, 16980) and x.nnz == 204986
    _check(x, [load(n) for n in ("train", "val", "test")])
