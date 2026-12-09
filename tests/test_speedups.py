'''
    Equivalence tests for the performance changes (see docs/PERFORMANCE.md).
    Each optimised function is compared with the original implementation in
    tests/reference_implementations.py.

    Run from the repository root:
        pytest tests/test_speedups.py -q
'''

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _loader import REPO_ROOT, load_functions, make_profiles  # noqa: E402
import reference_implementations as ref  # noqa: E402


@pytest.fixture(scope='module')
def fu():
    return load_functions()


@pytest.fixture(scope='module')
def profiles():
    return make_profiles()


def assert_same_frame(expected, actual):
    assert list(expected.columns) == list(actual.columns)
    pd.testing.assert_frame_equal(expected.reset_index(drop=True),
                                  actual.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)


# -----------------------------------------------------------------------------
# agg_data
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('agg_cols, agg_type', [
    (['treatment'], ['median']),
    (['treatment', 'well'], ['mean']),
    (['compound'], ['mean', 'std']),
])
def test_agg_data_matches_reference(fu, profiles, agg_cols, agg_type):
    expected = ref.agg_data_reference(profiles, fu['get_feature_columns'], fu['get_meta_columns'],
                                      agg_cols=agg_cols, agg_type=agg_type)
    actual = fu['agg_data'](profiles, agg_cols=agg_cols, agg_type=agg_type)
    assert_same_frame(expected, actual)


def test_agg_data_keeps_first_non_null_metadata(fu, profiles):
    df = profiles.copy()
    df.loc[0, 'concentration'] = np.nan
    expected = ref.agg_data_reference(df, fu['get_feature_columns'], fu['get_meta_columns'],
                                      agg_cols=['treatment'], agg_type=['median'])
    actual = fu['agg_data'](df, agg_cols=['treatment'], agg_type=['median'])
    assert_same_frame(expected, actual)


# -----------------------------------------------------------------------------
# Compute_NSC_KNN
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('nscb', [False, True])
@pytest.mark.parametrize('k', [1, 3])
@pytest.mark.parametrize('metric', ['cosine', 'euclidean'])
def test_nsc_knn_matches_reference(fu, profiles, nscb, k, metric):
    # Reference: same aggregation and filtering as Compute_NSC_KNN, original inner loop
    df_agg = fu['agg_data'](profiles, agg_cols=['treatment'], agg_type=['median'])
    df_agg = df_agg.groupby('moa').filter(lambda x: x['compound'].nunique() >= 2)
    if nscb:
        df_agg = df_agg.groupby('moa').filter(lambda x: x['Batch'].nunique() >= 2)
    y_true, y_pred, correct, total = ref.nsc_knn_reference(
        df_agg, fu['get_feature_columns'](df_agg), k=k, nscb=nscb, metric=metric)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fu['Compute_NSC_KNN'](profiles, agg_cols=['treatment'], agg_type=['median'], k=k,
                              nscb=nscb, metric=metric, get_conf_matrix=True)

    assert fu['captured']['y_true'] == y_true
    assert fu['captured']['y_pred'] == y_pred
    name = 'NSCB' if nscb else 'NSC'
    assert buf.getvalue().strip() == f'{name} Accuracy: {correct} correct out of {total} = {correct / total}'


def test_fixture_separates_nsc_from_nscb(fu, profiles):
    # Guards the test data: with the batch effect in make_profiles, excluding the
    # query's batch (NSCB) must change predictions, otherwise the NSCB tests above
    # could not detect a missing batch filter.
    preds = {}
    for nscb in (False, True):
        with contextlib.redirect_stdout(io.StringIO()):
            fu['Compute_NSC_KNN'](profiles, agg_cols=['treatment'], k=1, nscb=nscb, get_conf_matrix=True)
        preds[nscb] = list(fu['captured']['y_pred'])
    assert preds[False] != preds[True]


def test_nsc_knn_tie_goes_to_smallest_label(fu):
    # Two neighbours at equal distance with different labels, k=2: sklearn picks the
    # smallest label. Query compound 'q' (moa 'b') must therefore be predicted as 'a'.
    df = pd.DataFrame({
        'moa':        ['b', 'b', 'a', 'a', 'b'],
        'compound':   ['q', 'q2', 'p1', 'p2', 'q3'],
        'Batch':      ['x', 'x', 'x', 'x', 'x'],
        'treatment':  ['t0', 't1', 't2', 't3', 't4'],
        'f0_RAW_VALUE': [0.0, 1.0, -1.0, 5.0, 9.0],
        'f1_RAW_VALUE': [0.0, 0.0, 0.0, 0.0, 0.0],
    })
    with contextlib.redirect_stdout(io.StringIO()):
        fu['Compute_NSC_KNN'](df, agg_cols=['treatment'], k=2, metric='euclidean', get_conf_matrix=True)
    y_true, y_pred, _, _ = ref.nsc_knn_reference(
        fu['agg_data'](df, agg_cols=['treatment']), ['f0_RAW_VALUE', 'f1_RAW_VALUE'], k=2, metric='euclidean')
    assert fu['captured']['y_pred'] == y_pred
    assert fu['captured']['y_pred'][0] == 'a'


# -----------------------------------------------------------------------------
# Apply_gSpherize / metadata assembly
# -----------------------------------------------------------------------------

def test_apply_gspherize_matches_reference(fu, profiles):
    feature_columns = fu['get_feature_columns'](profiles)
    meta_cols = fu['get_meta_columns'](profiles)
    dmso = profiles[profiles['moa'] == 'DMSO'][feature_columns].to_numpy()
    sph = fu['Spherize'](method='ZCA', epsilon=2e-5, center=True).fit(dmso)
    corrected = pd.DataFrame(sph.transform(profiles[feature_columns].to_numpy()), columns=feature_columns)
    expected = ref.insert_meta_reference(corrected, profiles, meta_cols)

    actual = fu['Apply_gSpherize'](profiles, check_col='moa', control_key='DMSO',
                                   method='ZCA', REG_PARAM=2e-5, center=True)
    assert_same_frame(expected, actual)


def test_prepend_meta_columns_matches_insert_loop(fu, profiles):
    tsne_like = pd.DataFrame({'tSNE1': np.arange(len(profiles), dtype=float),
                              'tSNE2': -np.arange(len(profiles), dtype=float)})
    meta_cols = fu['get_meta_columns'](profiles)
    # Non-default index on the source, as after dropna() in get_tSNE_SSL
    source = profiles.set_index(np.arange(len(profiles)) * 3)
    expected = ref.insert_meta_reference(tsne_like, source, meta_cols)
    actual = fu['_prepend_meta_columns'](tsne_like, source, meta_cols)
    assert_same_frame(expected, actual)


# -----------------------------------------------------------------------------
# graph_connectivity
# -----------------------------------------------------------------------------

def test_graph_connectivity_matches_reference(fu):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 2))
    labels = rng.integers(0, 20, size=3000)
    assert fu['graph_connectivity'](X, labels) == ref.graph_connectivity_reference(X, labels)
    str_labels = np.array([f'cmpd_{v}' for v in labels])
    assert fu['graph_connectivity'](X, str_labels) == ref.graph_connectivity_reference(X, str_labels)


# -----------------------------------------------------------------------------
# DINO / DINOv2 attention (needs PyTorch >= 2.0)
# -----------------------------------------------------------------------------

def _load_attention_module():
    torch = pytest.importorskip('torch')
    path = REPO_ROOT / 'models' / 'dinos' / 'layers' / 'attention.py'
    spec = importlib.util.spec_from_file_location('dinos_attention_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
        pytest.skip('PyTorch < 2.0: fused attention path is not used')
    return torch, module


def test_fused_attention_matches_explicit_attention():
    torch, module = _load_attention_module()
    torch.manual_seed(0)
    attn = module.Attention(768, num_heads=12, qkv_bias=True).eval()
    x = torch.randn(2, 901, 768)  # 480 x 480 input, patch 16 -> 900 tokens + CLS
    try:
        with torch.inference_mode():
            module._SDPA_AVAILABLE = False
            expected = attn(x)
            module._SDPA_AVAILABLE = True
            actual = attn(x)
    finally:
        module._SDPA_AVAILABLE = True
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
