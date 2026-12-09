# Performance notes

This fork speeds up the evaluation helpers and the model inference code of DeepCellMorpho **without changing any result**. Every change computes the same quantity in a cheaper way. Model weights, embeddings, metrics and the figures and tables from the paper are not affected.

## Results

Measured with `scripts/benchmarks/benchmark_speed.py`: synthetic BBBC021-sized data (2,304 wells, 768 features), CPU with 16 threads, Python 3.12, NumPy 2.5, pandas 3.1, scikit-learn 1.9, PyTorch 2.15 (CPU build).

| Function | Before | After | Speed-up |
|---|---|---|---|
| `Compute_NSC_KNN` (NSC, k=1, cosine) | 4.63 s | 0.09 s | ~50× |
| `Compute_NSC_KNN` (NSC, k=3, cosine) | 4.56 s | 0.09 s | ~50× |
| `Compute_NSC_KNN` (NSCB, k=1, cosine) | 4.38 s | 0.21 s | ~21× |
| `Compute_NSC_KNN` (NSCB, k=3, cosine) | 4.23 s | 0.24 s | ~18× |
| `agg_data` (median per treatment) | 0.13 s | 0.04 s | ~3× |
| `graph_connectivity` (20k points, k=15) | 0.24 s | 0.09 s | ~3× |
| DINO/DINOv2 attention layer (batch 4, 901 tokens, CPU) | 0.42 s | 0.20 s | ~2× |

The `Compute_NSC_KNN` speed-up grows with the number of treatments: the old code trained a new KNN model for every treatment, so its cost grows roughly quadratically and includes a large fixed overhead per row.

For `Compute_NSC_KNN`, the "after" time includes the aggregation step, while the "before" time measures only the KNN loop. The speed-ups shown are therefore lower bounds. Timings vary between runs on a loaded machine.

## Changes

### 1. `Compute_NSC_KNN` (`utils/figures_utils.py`)

**Before:** for every aggregated treatment, the code filtered the DataFrame, fitted a new `KNeighborsClassifier` on the remaining rows and predicted a single sample. This used `iterrows()`, which is slow on its own.

**After:** the pairwise distance matrix is computed once with `sklearn.metrics.pairwise_distances`, using the same `metric`. For each treatment:

- the same rows are excluded as before: the same compound and, for NSCB, also the same batch;
- the treatment is skipped when no row with its MoA remains, as before;
- the `k` nearest remaining rows vote, and ties go to the smallest label. This is the rule `KNeighborsClassifier.predict` uses.

Printed accuracy, `y_true`, `y_pred` and the confusion matrix are identical.

### 2. `agg_data` (`utils/figures_utils.py`)

**Before:** `groupby(...).agg(dict)` with one entry per feature column. pandas then runs a separate aggregation for each of the ~768 columns.

**After:** a single `grouped[feature_columns].agg(agg_type)` call per aggregation type, plus `grouped[metadata].first()`. Values are identical, including how missing metadata is handled: `first` takes the first non-null value. The column order is identical too: features first, then metadata.

### 3. Metadata assembly in `Apply_gSpherize`, `get_tSNE_SSL` and `get_tSNE_SSL_bbbc021`

**Before:** a loop of `df.insert(0, col, ...)`, one call per metadata column. Each insert reorganises the DataFrame.

**After:** the new helper `_prepend_meta_columns` builds the metadata block once and joins it with a single `pd.concat`. The column order is the same as before: metadata in reverse order, then the features.

The t-SNE calls also pass `n_jobs=-1`. This only parallelises scikit-learn's nearest-neighbour search and does not change the embedding.

### 4. `graph_connectivity` (`utils/tables_utils.py`)

The Python loop over all samples is replaced by a single NumPy comparison: `labels[indices] == labels[:, None]`. The score is bit-identical.

### 5. DINO/DINOv2 attention (`models/dinos/layers/attention.py`)

When xFormers is not installed, the DINO models fall back to the plain `Attention` module. That module materialises the full N × N attention matrix: 901 × 901 per head for a 480 × 480 input. With PyTorch ≥ 2.0, that fallback now uses `torch.nn.functional.scaled_dot_product_attention`, which is faster and needs much less memory. Its default scale is `head_dim ** -0.5`, the same as `self.scale`. Outputs agree with the explicit computation to about 4e-8.

The repository pins `torch==1.13`, which has no `scaled_dot_product_attention`. In that case the original code path runs unchanged. When xFormers is installed, `MemEffAttention` uses xFormers as before.

### 6. `models/run_inference.ipynb`

The embedding cells for MAE, iTPN, DINO and DINOv2 now run inside `torch.inference_mode()`. The MAE and iTPN models are not frozen, so before this change PyTorch recorded an autograd graph during every forward pass. That cost time and GPU memory for nothing. The embeddings are unchanged.

### 7. BLAS threads (`utils/figures_utils.py`)

`OPENBLAS_NUM_THREADS` is still set to `1` by default. It now uses `os.environ.setdefault`, so you can override it by setting the variable before importing NumPy or `figures_utils`. More BLAS threads speed up PCA, `eigh` (sphering) and cosine-similarity heatmaps. The last floating-point digits may then differ slightly from a single-threaded run, which is why the default is unchanged.

## Verification

```bash
pip install pytest numpy pandas scipy scikit-learn   # torch >= 2.0 optional, for the attention test
pytest tests/test_speedups.py -q
python scripts/benchmarks/benchmark_speed.py
```

`tests/test_speedups.py` compares every optimised function with the original implementation, kept in `tests/reference_implementations.py`:

- `agg_data`: three aggregation settings, plus a case with missing metadata. Values and column order are compared.
- `Compute_NSC_KNN`: NSC and NSCB, k = 1 and 3, cosine and Euclidean distance. `y_true`, `y_pred` and the printed accuracy are compared. Separate tests cover the tie rule and check that the test data really separates NSC from NSCB.
- `Apply_gSpherize` and `_prepend_meta_columns`, including a source with a non-default index.
- `graph_connectivity` with integer and string labels.
- The fused attention against the explicit attention. This test is skipped without PyTorch ≥ 2.0.

`figures_utils.py` imports torch, rdkit, venny4py and plotly at module level. To keep the tests light, `tests/_loader.py` extracts only the functions under test with `ast`. The tests then need just NumPy, pandas, SciPy and scikit-learn.

**Mutation check:** each of these deliberate bugs makes tests fail:

- removing the NSCB batch filter;
- reversing the tie rule;
- changing the metadata column order.

Result: 18 passed on the setup listed above.

## Not changed (observations)

These points affect results, so they are left as they are and only documented here:

- `Spherize.fit` receives a NumPy array from `Apply_gSpherize`. For an array, `X.mean()` is the mean over all values, not one mean per column. pycytominer, the reference implementation, works on a DataFrame and centres per column.
- `run_phenotypic_consistency(..., use_multilabel=True)` raises a `NameError`, because `multilabel` (from `copairs`) is never imported.
- `plot_5_channels_HCI` is defined twice in `figures_utils.py`. Only the second definition, which takes an `(H, W, 5)` array, is in effect.
