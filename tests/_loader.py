'''
    Helpers shared by the equivalence tests and the benchmark script.

    utils/figures_utils.py imports torch, rdkit, venny4py, plotly, ... at module
    level, and it imports utils/tables_utils.py through the `deepcellmorpho`
    package name. To keep the tests light, the functions under test are
    extracted from the source files with `ast` and executed in a namespace that
    only provides numpy / pandas / scipy / scikit-learn.
'''

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import median_abs_deviation
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[1]

FUNCTION_NAMES = {
    'get_feature_columns',
    'get_meta_columns',
    'agg_data',
    'Compute_NSC_KNN',
    'Apply_gSpherize',
    '_prepend_meta_columns',
    'Spherize',
    'graph_connectivity',
}


def load_functions(repo_root=REPO_ROOT):
    '''
        Returns a namespace dict with the functions in FUNCTION_NAMES taken from
        utils/figures_utils.py and utils/tables_utils.py of `repo_root`.
        `plot_confusion_matrix` is replaced by a stub that records y_true / y_pred
        in namespace['captured'], so Compute_NSC_KNN can be compared directly.
    '''
    namespace = dict(
        np=np, pd=pd, eigh=eigh, median_abs_deviation=median_abs_deviation,
        BaseEstimator=BaseEstimator, TransformerMixin=TransformerMixin,
        pairwise_distances=pairwise_distances,
        KNeighborsClassifier=KNeighborsClassifier, NearestNeighbors=NearestNeighbors,
    )
    for rel_path in ('utils/figures_utils.py', 'utils/tables_utils.py'):
        source = (Path(repo_root) / rel_path).read_text(encoding='utf-8')
        tree = ast.parse(source)
        for node in tree.body:
            if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                    and node.name in FUNCTION_NAMES
                    and node.name not in namespace):
                module = ast.Module(body=[node], type_ignores=[])
                exec(compile(module, rel_path, 'exec'), namespace)

    captured = {}

    def plot_confusion_matrix_stub(y_true, y_pred, classes, **kwargs):
        captured['y_true'] = list(y_true)
        captured['y_pred'] = list(y_pred)

    namespace['plot_confusion_matrix'] = plot_confusion_matrix_stub
    namespace['captured'] = captured
    return namespace


def make_profiles(n_moa=8, compounds_per_moa=6, concentrations=3, wells=4,
                  n_features=128, n_batches=5, batch_effect=1.5, seed=0):
    '''
        Synthetic BBBC021-like well-level profiles: feature columns contain
        'RAW_VALUE', metadata columns are moa / compound / concentration /
        Batch / treatment / well. MoA 0 is the DMSO control.
        Every batch adds its own offset (scaled by batch_effect), so that
        same-batch neighbours matter and NSC and NSCB give different results.
    '''
    rng = np.random.default_rng(seed)
    batch_offsets = batch_effect * rng.normal(size=(n_batches, n_features))
    meta_rows, feature_rows = [], []
    for m in range(n_moa):
        centre = rng.normal(size=n_features)
        for c in range(compounds_per_moa):
            for k in range(concentrations):
                for w in range(wells):
                    batch = (c + k) % n_batches
                    meta_rows.append({
                        'moa': 'DMSO' if m == 0 else f'moa_{m}',
                        'compound': f'cmpd_{m}_{c}',
                        'concentration': k,
                        'Batch': f'batch_{batch}',
                        'treatment': f'cmpd_{m}_{c}_{k}',
                        'well': f'well_{w}',
                    })
                    feature_rows.append(0.5 * centre + batch_offsets[batch] + rng.normal(size=n_features))
    features = pd.DataFrame(np.asarray(feature_rows),
                            columns=[f'feat_{i}_RAW_VALUE' for i in range(n_features)])
    return pd.concat([pd.DataFrame(meta_rows), features], axis=1)
