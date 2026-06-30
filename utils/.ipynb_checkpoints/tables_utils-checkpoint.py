'''
    This utils file contains a number of functions for the SSL/JUMP-CP tables generation
'''

import pandas as pd
import numpy as np
import os
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.stats import chi2
import pickle
import copairs
from copairs.map import average_precision, mean_average_precision
from scipy.special import comb

################################################################################
# Table 01.                                                                    #
################################################################################

def get_stats_table(df, output_name, compound_column='compoundNumber', split='train'):
    # Group by 'Metadata_Plate' and 'Metadata_Source' and count the number of unique 'Metadata_Well' values for each combination
    wells_per_plate_source = df.groupby(['Metadata_Plate', 'Metadata_Source'])['Metadata_Well'].nunique().reset_index()

    # Rename the columns for clarity
    wells_per_plate_source.columns = ['Metadata_Plate', 'Metadata_Source', 'Number of Wells']

    # Calculate the total number of wells across all plates for each source
    total_wells_per_source = wells_per_plate_source.groupby('Metadata_Source')['Number of Wells'].sum().reset_index()

    # Rename the columns for clarity
    total_wells_per_source.columns = ['Metadata_Source', 'Total Number of Wells']

    # Calculate the total number of plates
    total_plates = df['Metadata_Plate'].nunique()

    # Calculate the total number of plates per source
    total_plates_per_source = df.groupby('Metadata_Source')['Metadata_Plate'].nunique().reset_index()

    # Rename the columns for clarity
    total_plates_per_source.columns = ['Metadata_Source', 'Total Number of Plates']

    # Calculate the total number of batch ids per source
    total_batch_id_per_source = df.groupby('Metadata_Source')['Metadata_batch_id'].nunique().reset_index()

    # Rename the columns for clarity
    total_batch_id_per_source.columns = ['Metadata_Source', 'Total Number of Batch IDs']

    # Calculate the total number of compound numbers per source
    total_compound_number_per_source = df.groupby('Metadata_Source')[compound_column].nunique().reset_index()

    # Rename the columns for clarity
    total_compound_number_per_source.columns = ['Metadata_Source', 'Total Number of Compound Numbers']

    # Calculate the total number of field IDs per source
    total_field_id_per_source = df.groupby('Metadata_Source')['Metadata_FieldID'].nunique().reset_index()

    # Rename the columns for clarity
    total_field_id_per_source.columns = ['Metadata_Source', 'Total Number of Field IDs']

    # Merge all DataFrames on 'Metadata_Source'
    merged_df = pd.merge(total_batch_id_per_source, total_plates_per_source, on='Metadata_Source')
    merged_df = pd.merge(merged_df, total_wells_per_source, on='Metadata_Source')
    merged_df = pd.merge(merged_df, total_field_id_per_source, on='Metadata_Source')
    merged_df = pd.merge(merged_df, total_compound_number_per_source, on='Metadata_Source')
    
    # Rename the columns for clarity
    merged_df.columns = ['Source', 'Batches', 'Plates', 'Wells', 'FoVs', 'Compounds']

    # Convert 'Source' to a numerical type if it represents numerical values
    merged_df['Source'] = merged_df['Source'].astype(str).str.extract('(\d+)').astype(int)

    # Sort the DataFrame by 'Source'
    merged_df = merged_df.sort_values(by='Source').reset_index(drop=True)
    
    if split == 'train':
        merged_df['FoVs'] = 1

    # Calculate the new column 'Microscopic Images' assuming 'FoVs' is numeric for multiplication
    merged_df['FoVs'] = merged_df['FoVs'].replace('-', 1).astype(int)
    merged_df['Microscopic Images'] = merged_df['Wells'] * merged_df['FoVs'] * 5

    # Calculate the summary row
    summary = {
     'Source': 'Total',
     'Batches': merged_df['Batches'].sum(),
     'Plates': merged_df['Plates'].sum(),
     'Wells': merged_df['Wells'].sum(),
     'FoVs': '-',
     'Compounds': df[compound_column].nunique(),
    }
    
    # Append the summary row to the DataFrame using concat
    summary_df = pd.DataFrame([summary])
    summary_df['Microscopic Images'] = merged_df['Microscopic Images'].sum()  # Set the total for Microscopic Images
    merged_df = pd.concat([merged_df, summary_df], ignore_index=True)

    os.makedirs(os.path.dirname(output_name), exist_ok=True)
    merged_df.to_csv(output_name, index=False)
    
    print(merged_df)
    
    return merged_df


################################################################################
# Table 02.                                                                    #
################################################################################

def graph_connectivity(X, labels, k=15):
    """
    Graph connectivity metric to evaluate batch effect
    
    Parameters:
    X : array-like, shape (n_samples, n_features)
        The data matrix.
    labels : array-like, shape (n_samples,)
        The labels for each sample (e.g., compound or biological concept).
    k : int, optional (default=15)
        The number of nearest neighbors to use.
    
    Returns:
    graph_conn_score : float
        The graph connectivity score.
    """
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    
    # Compute the k-nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
    _, indices = nbrs.kneighbors(X)
    
    # Remove the first column because it is the point itself
    indices = indices[:, 1:]
    
    # Compute the connectivity score
    connectivity = 0
    for i in range(n_samples):
        neighbor_labels = labels[indices[i]]
        connectivity += np.sum(neighbor_labels == labels[i])
    
    # Normalize the connectivity score
    max_connectivity = k * n_samples
    graph_conn_score = connectivity / max_connectivity
    
    return graph_conn_score

def evaluate_clusters(df, Targets_Interest):
    # Filter the dataframe to include only the targets of interest
    well_idx = df.index[df['compound_id'].isin(Targets_Interest)].tolist()
    df_subset = df.iloc[well_idx, :]

    # Extract the features for clustering
    X = df_subset[['tSNE1', 'tSNE2']].values

    # Encode the labels
    Labels_string = df_subset['compound_id'].values
    label_encoder = LabelEncoder()
    Labels_numerical = label_encoder.fit_transform(Labels_string)

    # Compute Silhouette Score
    silhouette = silhouette_score(X, Labels_numerical)

    # Compute Graph Connectivity Score
    graph_conn_score = graph_connectivity(X, Labels_numerical)

    print(f"Silhouette Score: {silhouette}")
    print(f"Graph Connectivity Score: {graph_conn_score}")

    return silhouette, graph_conn_score

def save_clustering_metrics(dataframes, targets_interest, save_path):
    """
    Evaluate clustering performance on a list of DataFrames based on given targets of interest.

    Parameters:
    - dataframes: dict of DataFrames to evaluate (keys as model names)
    - targets_interest: list of targets to evaluate
    - save_path: path to save the results CSV file
    """
    
    # Initialize a list to store the results
    results = []

    # Evaluate each DataFrame
    for name, df in dataframes.items():
        print('\nModel: ', name)
        silhouette, graph_conn_score = evaluate_clusters(df, targets_interest)
        results.append({
            'Model': name,
            'Silhouette Score': f"{silhouette:.4f}",
            'Graph Connectivity': f"{graph_conn_score:.4f}",
        })
    
    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save the results to a CSV file
    results_df.to_csv(save_path, index=False)
    print(f"\nEvaluation results saved to {save_path}")
    
    
################################################################################
# Table XX.                                                                    #
################################################################################

from typing import Union

def get_feature_columns(df_d, key_v ='RAW_VALUE'):
    '''
        returns set of features
    '''
    feature_columns = [col for col in df_d.columns if key_v in col] 
    return feature_columns
#------------------------------
def get_meta_columns(df_d, key_v ='RAW_VALUE'):
    '''
        returns set of features
    '''
    meta_columns = [col for col in df_d.columns if key_v not in col] 
    return meta_columns

def assign_reference_index(
    df: pd.DataFrame,
    condition: Union[str, pd.Index],
    reference_col: str = "Metadata_Reference_Index",
    default_value: int = -1,
    inplace: bool = False,
):
    """Assign reference index to a specified column based on a given condition."""
    if not inplace:
        df = df.copy()
    df[reference_col] = default_value
    if isinstance(condition, str):
        condition = df.query(condition).index
    df.loc[condition, reference_col] = condition
    return df if not inplace else None

def compute_copairs_AP(df_d:pd.DataFrame(), 
                       pos_sameby=[], 
                       pos_diffby=[], 
                       neg_sameby=[], 
                       neg_diffby=[], 
                       dmso_in_col='broad_sample', 
                       dmso_value='DMSO' , 
                       key_val='RAW_VALUE'):
    '''
        computes phenotypic_activity using average_precision provided by the copiars tool [Kalinin et al Nat Comm 2025]
        phenotypic_activity is a metric for assessing whether a perturbation reliably retrieves its own replicates over controls (DMSO)
        #refs: 
            1.https://github.com/cytomining/copairs/blob/main/examples/phenotypic_activity.ipynb
            2.https://www.nature.com/articles/s41467-025-60306-2
            3.https://github.com/cytomining/copairs
    '''
    #---Seperate metadata from Profiles
    feat_cols = get_feature_columns(df_d, key_v=key_val)
    profiles = df_d[feat_cols].values
    meta_cols = get_meta_columns(df_d, key_v=key_val)
    metadata = df_d[meta_cols]
    if 'index' in metadata.columns:
        metadata.drop(columns=['index'], inplace=True)
    #---Apply copair's average_precision
    print('>>> phenotypic activity:')
    activity_ap = average_precision(metadata, profiles, pos_sameby, pos_diffby, neg_sameby, neg_diffby)
    activity_ap = activity_ap.query(f"{dmso_in_col} != '{dmso_value}'")
    activity_ap.reset_index(drop=True, inplace=True)
    print('analysis completed<<<')
    return activity_ap

def run_phenotypic_consistency(df_map, 
                               df_activity,
                               agg_by=["broad_sample", "target", "Metadata_batch_id"],
                               cmpd_col='broad_sample',
                               pos_sameby=['target'],
                               pos_diffby=["broad_sample", "Metadata_batch_id"],
                               neg_sameby=[], 
                               neg_diffby=["target"],
                               null_size=100000,
                               fdr_tr=0.05,
                               filter_out_inactive_cmpds=False,
                               use_multilabel = False,
                               multi_label_col = None,
                               key_val='RAW_VALUE'):
    '''
        implements the Phenotypic Consistency using the public copiars tool [Kalinin et al Nat Comm 2025]
        df_map: dataframe with mean_average_precision computed using the phenotypic activity pipeline
        df_activity: original data with additional column added by the copair function assign_reference_index
    '''
    #Step1: only keep active compounds, i.e. those with corrected p-value < 0.05
    if filter_out_inactive_cmpds:
        active_compounds = df_map.query("below_corrected_p")[cmpd_col]
        df_d = df_activity.query(f"{cmpd_col} in @active_compounds")
    else:
        df_d = df_activity

    #Step2: aggregate replicates by taking the median of each feature
    feature_cols = get_feature_columns(df_d, key_v=key_val)
    if agg_by is not None:
        df_d = df_d.groupby(agg_by, as_index=False)[feature_cols].median()
        df_d[pos_sameby[0]] = df_d[pos_sameby[0]].str.split("|").apply(lambda x: ','.join(x) if isinstance(x, list) else str(x))

    #Step3: run average precision
    profiles = df_d[feature_cols].values
    meta_cols = get_meta_columns(df_d, key_v=key_val)
    metadata = df_d[meta_cols]

    if use_multilabel:
        activity_ap_consistency = multilabel.average_precision(metadata, profiles, pos_sameby, pos_diffby, neg_sameby, neg_diffby, multilabel_col=multi_label_col)
    else:
        activity_ap_consistency = average_precision(metadata, profiles, pos_sameby, pos_diffby, neg_sameby, neg_diffby)
    activity_ap_consistency[pos_sameby[0]] = activity_ap_consistency[pos_sameby[0]].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x))
    activity_ap_consistency.reset_index(drop=True, inplace=True)

    #Step4:run mean_average_precision
    target_maps_consistency = mean_average_precision(
    activity_ap_consistency, pos_sameby, null_size=null_size, threshold=fdr_tr, seed=0)
    target_maps_consistency["-log10(p-value)"] = -target_maps_consistency["corrected_p_value"].apply(np.log10)
    return target_maps_consistency