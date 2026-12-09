'''
    Times the optimised functions against the original implementations
    (tests/reference_implementations.py) on synthetic BBBC021-sized data.

    Run from the repository root:
        python scripts/benchmarks/benchmark_speed.py [--features 768] [--repeats 3]

    Optional: if PyTorch >= 2.0 is installed, one DINO/DINOv2 attention layer is
    timed as well (explicit attention vs. fused scaled_dot_product_attention).
'''

import argparse
import contextlib
import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'tests'))
from _loader import load_functions, make_profiles  # noqa: E402
import reference_implementations as ref  # noqa: E402


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        times.append(time.perf_counter() - start)
    return min(times)


def row(name, before, after):
    print(f'{name:<44} {before:>10.3f} s {after:>10.3f} s {before / after:>8.1f}x')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=int, default=768)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()

    fu = load_functions()
    df = make_profiles(n_moa=12, compounds_per_moa=8, concentrations=4, wells=6,
                       n_features=args.features)
    print(f'{len(df)} wells, {args.features} features, best of {args.repeats}\n')
    print(f'{"function":<44} {"before":>12} {"after":>12} {"speed-up":>9}')

    gfc, gmc = fu['get_feature_columns'], fu['get_meta_columns']

    row('agg_data (median per treatment)',
        best_of(lambda: ref.agg_data_reference(df, gfc, gmc, ['treatment'], ['median']), args.repeats),
        best_of(lambda: fu['agg_data'](df, ['treatment'], ['median']), args.repeats))

    df_agg = fu['agg_data'](df, ['treatment'], ['median'])
    feats = gfc(df_agg)
    for nscb in (False, True):
        for k in (1, 3):
            name = f'Compute_NSC_KNN ({"NSCB" if nscb else "NSC"}, k={k}, cosine)'
            # The reference only times the per-row KNN loop; the optimised timing
            # includes aggregation as well, so the speed-up is a lower bound.
            row(name,
                best_of(lambda: ref.nsc_knn_reference(df_agg, feats, k=k, nscb=nscb), 1),
                best_of(lambda: fu['Compute_NSC_KNN'](df, agg_cols=['treatment'], k=k, nscb=nscb),
                        args.repeats))

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    labels = rng.integers(0, 30, size=20000)
    row('graph_connectivity (20k points, k=15)',
        best_of(lambda: ref.graph_connectivity_reference(X, labels), args.repeats),
        best_of(lambda: fu['graph_connectivity'](X, labels), args.repeats))

    try:
        import torch
    except ImportError:
        print('\nPyTorch not installed: attention benchmark skipped.')
        return
    if not hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
        print('\nPyTorch < 2.0: attention benchmark skipped.')
        return
    path = REPO_ROOT / 'models' / 'dinos' / 'layers' / 'attention.py'
    spec = importlib.util.spec_from_file_location('dinos_attention_bench', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    attn = module.Attention(768, num_heads=12, qkv_bias=True).eval().to(device)
    x = torch.randn(4, 901, 768, device=device)

    def run(use_sdpa):
        module._SDPA_AVAILABLE = use_sdpa
        with torch.inference_mode():
            attn(x)
        if device == 'cuda':
            torch.cuda.synchronize()

    run(False), run(True)  # warm-up
    row(f'DINO attention layer (batch 4, 901 tokens, {device})',
        best_of(lambda: run(False), args.repeats),
        best_of(lambda: run(True), args.repeats))
    module._SDPA_AVAILABLE = True


if __name__ == '__main__':
    main()
