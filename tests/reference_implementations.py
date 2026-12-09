'''
    The original (pre-optimisation) implementations, kept verbatim apart from
    being parameterised with their helpers. The tests compare the optimised code
    in utils/ against these references.
'''

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


def agg_data_reference(df_d, get_feature_columns, get_meta_columns,
                       agg_cols=['well', 'field'], agg_type=['median']):
    feat_names = get_feature_columns(df_d)
    meta_names = get_meta_columns(df_d)

    df_agg = pd.DataFrame()

    for agg_t in agg_type:
        agg_functions = {feat: agg_t for feat in feat_names}
        agg_functions.update({meta_col: 'first' for meta_col in meta_names})

        df_temp = df_d.groupby(agg_cols, as_index=False).agg(agg_functions)

        if df_agg.empty:
            df_agg = df_temp
        else:
            for feat in feat_names:
                df_agg[feat] += df_temp[feat]

    return df_agg


def nsc_knn_reference(df_agg, feature_columns, label_col='moa', k=1, nscb=False, metric='cosine'):
    '''
        Inner loop of the original Compute_NSC_KNN: a new KNeighborsClassifier
        per row. Returns (y_true, y_pred, correct, total).
    '''
    y_true, y_pred = [], []
    correct, total = 0, 0
    for idx, row in df_agg.iterrows():
        OneCmpd_features = row[feature_columns].values.reshape(1, -1)
        batch_id, cmpd_name, ref_moa = row['Batch'], row['compound'], row[label_col]

        df_agg_remaining = df_agg[(df_agg['compound'] != cmpd_name) & (df_agg['Batch'] != batch_id if nscb else True)]

        if ref_moa not in df_agg_remaining[label_col].unique():
            continue

        x_tr, y_tr = df_agg_remaining[feature_columns].values, df_agg_remaining[label_col].values
        my_knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
        my_knn.fit(x_tr, y_tr)
        pred_moa = my_knn.predict(OneCmpd_features)[0]

        y_true.append(ref_moa)
        y_pred.append(pred_moa)
        if ref_moa == pred_moa:
            correct += 1
        total += 1
    return y_true, y_pred, correct, total


def insert_meta_reference(df_features, df_source, meta_cols):
    '''
        The original loop used by Apply_gSpherize and the get_tSNE_SSL helpers.
    '''
    df_out = df_features.copy()
    for colname in meta_cols:
        df_out.insert(0, colname, df_source[colname].values)
    return df_out


def graph_connectivity_reference(X, labels, k=15):
    n_samples = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, indices = nbrs.kneighbors(X)
    indices = indices[:, 1:]
    connectivity = 0
    for i in range(n_samples):
        neighbor_labels = labels[indices[i]]
        connectivity += np.sum(neighbor_labels == labels[i])
    return connectivity / (k * n_samples)
