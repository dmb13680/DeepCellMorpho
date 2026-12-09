'''
    This utils file contains a number of functions for the figures generation
'''

import os
# Default stays single-threaded BLAS (as before). To use more cores for linear algebra
# set OPENBLAS_NUM_THREADS yourself before importing numpy / this module.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

# =============================================================================
# Standard library
# =============================================================================
import os
import sys
import glob
import json
import math
import pickle
import random
import argparse
import warnings
import ast
import re
import importlib
from pathlib import Path
from itertools import product, chain
from math import pi

# =============================================================================
# Numerical / scientific computing
# =============================================================================
import numpy as np
import pandas as pd
import scipy
from scipy.stats import (
    ttest_ind,
    median_abs_deviation,
)
from scipy.ndimage import zoom
from scipy.linalg import eigh

# =============================================================================
# Machine Learning
# =============================================================================
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances

# =============================================================================
# Deep Learning
# =============================================================================
import torch
from torchvision import transforms

# =============================================================================
# Plotting / Visualization
# =============================================================================
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MultipleLocator
import matplotlib.patches as mpatches

import seaborn as sns
import colorcet as cc
import plotly.express as px
from upsetplot import UpSet
from venny4py.venny4py import venny4py

# =============================================================================
# Imaging
# =============================================================================
from PIL import Image

from skimage import io
from skimage.io import imread

# =============================================================================
# Chemistry
# =============================================================================
from rdkit import Chem
from rdkit.Chem import Draw

# =============================================================================
# Miscellaneous packages
# =============================================================================
from natsort import natsorted

# =============================================================================
# Local imports
# =============================================================================
import deepcellmorpho.utils.tables_utils as tables_utils

importlib.reload(tables_utils)
from deepcellmorpho.utils.tables_utils import *

# =============================================================================
# Warnings
# =============================================================================
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="matplotlib.font_manager"
)


################################################################################
# Figure 02.                                                                   #
################################################################################

def plot_with_without_post_proc(df_path='merged_ablation_post_processing_results.csv',
                                xx='mAP_pnsb',
                                yy='mAP_nscb',
                                show_legends=True,
                                figsize=(9, 7),
                                save_dir='illustrations/figure_02/'):

    # Load the data
    df = pd.read_csv(df_path)
    df.replace("Cell Profiler", "CellProfiler", inplace=True)

    # Create a new column for the combination of sphering, mad_wholePlate, and harmony
    df['combination'] = df.apply(
        lambda row: f"{row['sphering']}_{row['mad_wholePlate']}_{row['harmony']}",
        axis=1
    )

    # Select only numeric columns for mean calculation
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    group_cols = ['method', 'combination']
    mean_df = df[group_cols + numeric_cols].groupby(group_cols).mean().reset_index()

    # Keep only fully on and fully off combinations
    with_post_processing_rows = mean_df[mean_df['combination'] == 'True_True_True']
    no_post_processing_rows = mean_df[mean_df['combination'] == 'False_False_False']

    # Combine the filtered rows
    filtered_df = pd.concat(
        [with_post_processing_rows, no_post_processing_rows],
        ignore_index=True
    ).drop_duplicates()

    # Create a new column indicating exact labels
    def post_processing_label(combination):
        if combination == 'True_True_True':
            return 'With Post-processing'
        elif combination == 'False_False_False':
            return 'Without Post-processing'
        else:
            return None

    filtered_df['post_processing'] = filtered_df['combination'].apply(post_processing_label)
    filtered_df = filtered_df[filtered_df['post_processing'].notna()].copy()

    # Define custom color palette for the combinations
    palette = {
        'With Post-processing': '#98df8a',   # Green
        'Without Post-processing': '#ff9896' # Red
    }

    # Define custom marker dictionary for the methods
    markers = {
        'iTPN HiViT-B16': 'o',
        'MAE ViT-B16': '*',
        'DINO ViT-B16': 's',
        'DINOv2 ViT-B16': 'D',
        'CellProfiler': '^',
    }

    sns.set(style="whitegrid", context="talk")

    plt.figure(figsize=figsize)
    scatter = sns.scatterplot(
        data=filtered_df,
        x=xx,
        y=yy,
        hue='post_processing',
        style='method',
        palette=palette,
        markers=markers,
        s=600,
        edgecolor='w',
        linewidth=0.5,
        legend=show_legends
    )

    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)

    if show_legends:
        handles, labels = scatter.get_legend_handles_labels()

        method_labels = [label for label in labels if label in markers.keys()]
        method_handles = [handle for handle, label in zip(handles, labels) if label in markers.keys()]

        method_legend = plt.legend(
            method_handles, method_labels,
            fontsize=20, loc='lower right',
            frameon=False, title=None, prop={'weight': 'bold'}
        )
        plt.gca().add_artist(method_legend)

        second_legend_handles = [
            Line2D([0], [0], marker='s', color='w', label='With Post-processing',
                   markerfacecolor=palette['With Post-processing'], markersize=20),
            Line2D([0], [0], marker='s', color='w', label='Without Post-processing',
                   markerfacecolor=palette['Without Post-processing'], markersize=20)
        ]

        post_processing_legend = plt.legend(
            second_legend_handles,
            ['With Post-processing', 'Without Post-processing'],
            fontsize=20,
            loc='upper left',
            frameon=False,
            title=None,
            prop={'weight': 'bold'}
        )
        plt.gca().add_artist(post_processing_legend)

    # Titles and labels
    if xx == 'mAP_pnsb':
        plt.xlabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=24, weight='bold')
    elif xx == 'mAP_nscb':
        plt.xlabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=24, weight='bold')
    else:
        plt.xlabel(xx, fontsize=24, weight='bold')

    if yy == 'mAP_nscb':
        plt.ylabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=24, weight='bold')
    elif yy == 'accuracy':
        plt.ylabel('Accuracy', fontsize=24, weight='bold')
    else:
        plt.ylabel(yy, fontsize=24, weight='bold')

    plt.grid(False)
    plt.gca().set_facecolor('white')

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/part_a_xx_{xx}_yy_{yy}.png", dpi=200, transparent=True)
    plt.show()



def plot_metrics_box_plots(csv_file, methods, output_file):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="FixedFormatter should only be used together with FixedLocator")

    # Load the data
    data = pd.read_csv(csv_file)

    # Define the conditions for post-processing
    conditions_false = (
        (data['sphering'] == False) &
        (data['mad_wholePlate'] == False) &
        (data['harmony'] == False)
    )
    conditions_true = (
        (data['sphering'] == True) &
        (data['mad_wholePlate'] == True) &
        (data['harmony'] == True)
    )

    # Filter the data for each condition
    data_false = data[conditions_false]
    data_true = data[conditions_true]

    # Combine the filtered data
    filtered_data = pd.concat([data_false, data_true]).copy()

    # Add a column to indicate the condition
    filtered_data['Condition'] = 'False False False'
    filtered_data.loc[data_true.index, 'Condition'] = 'True True True'

    # Filter to include only the specified methods
    filtered_data = filtered_data[filtered_data['method'].isin(methods)].copy()

    # Create a new column combining method and condition
    filtered_data['method_condition'] = (
        filtered_data['method'] + ' (' + filtered_data['Condition'] + ')'
    )

    # Define a custom pastel color palette
    custom_palette = {
        'Cell Profiler (False False False)': sns.color_palette("pastel")[1],
        'Cell Profiler (True True True)': sns.color_palette("pastel")[1],
        'MAE ViT-B16 (False False False)': sns.color_palette("pastel")[3],
        'MAE ViT-B16 (True True True)': sns.color_palette("pastel")[3],
        'iTPN HiViT-B16 (False False False)': sns.color_palette("pastel")[2],
        'iTPN HiViT-B16 (True True True)': sns.color_palette("pastel")[2],
        'DINO ViT-B16 (False False False)': sns.color_palette("pastel")[4],
        'DINO ViT-B16 (True True True)': sns.color_palette("pastel")[4],
        'DINOv2 ViT-B16 (False False False)': sns.color_palette("pastel")[0],
        'DINOv2 ViT-B16 (True True True)': sns.color_palette("pastel")[0]
    }

    sns.set_style('white')
    plt.style.use('seaborn-poster')

    plt.rcParams.update({
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
    })

    # Define the order of the methods
    method_order = [
        'Cell Profiler (False False False)', 'Cell Profiler (True True True)',
        'MAE ViT-B16 (False False False)', 'MAE ViT-B16 (True True True)',
        'iTPN HiViT-B16 (False False False)', 'iTPN HiViT-B16 (True True True)',
        'DINO ViT-B16 (False False False)', 'DINO ViT-B16 (True True True)',
        'DINOv2 ViT-B16 (False False False)', 'DINOv2 ViT-B16 (True True True)'
    ]

    # Keep only method_condition values that actually exist
    method_order_present = [m for m in method_order if m in filtered_data['method_condition'].unique()]

    # Define metrics to plot and labels
    metrics = ['mAP_pnsb', 'accuracy', 'mAP_nscb']
    metric_labels = [
        'mean mAP Phenotypic Distinctiveness (PNSB)',
        'Accuracy',
        'mean mAP Phenotypic Consistency (NSCB)'
    ]

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), sharey=False)

    for ax, metric, label in zip(axes, metrics, metric_labels):
        sns.boxplot(
            data=filtered_data,
            x='method_condition',
            y=metric,
            palette=custom_palette,
            showfliers=True,
            width=0.6,
            order=method_order_present,
            ax=ax,
            flierprops=dict(
                marker='o',
                markersize=4,
                markerfacecolor='black',
                markeredgecolor='black',
                markeredgewidth=0.4,
                alpha=0.6
            )
        )


        # Calculate p-values between False False False and True True True for each method
        p_values = {}
        for method in methods:
            vals_false = filtered_data[
                (filtered_data['method'] == method) &
                (filtered_data['Condition'] == 'False False False')
            ][metric]

            vals_true = filtered_data[
                (filtered_data['method'] == method) &
                (filtered_data['Condition'] == 'True True True')
            ][metric]

            if not vals_false.empty and not vals_true.empty:
                _, p_value = ttest_ind(vals_false, vals_true, equal_var=False)
                p_values[method] = p_value

        # Plot brackets + p-values
        y_max = filtered_data[metric].max()
        y_min = filtered_data[metric].min()
        y_range = y_max - y_min
        if y_range == 0:
            y_range = 0.05

        y_step = y_range * 0.08
        h = y_range * 0.03
        bracket_y = y_max + y_step

        for method, p_value in p_values.items():
            false_label = method + ' (False False False)'
            true_label = method + ' (True True True)'

            if false_label not in method_order_present or true_label not in method_order_present:
                continue

            x_false = method_order_present.index(false_label)
            x_true = method_order_present.index(true_label)

            ax.plot(
                [x_false, x_false, x_true, x_true],
                [bracket_y, bracket_y + h, bracket_y + h, bracket_y],
                lw=1.5,
                color='black'
            )

            # Format p-value as e^{...}
            mantissa, exponent = f"{p_value:.1e}".split("e")
            exponent = int(exponent)
            p_text = rf"${mantissa}e^{{{exponent}}}$"

            ax.text(
                (x_false + x_true) / 2,
                bracket_y + h,
                p_text,
                ha='center',
                va='bottom',
                color='black',
                fontsize=14,
                fontweight='bold'
            )

        # Axis formatting
        ax.set_xlabel('')
        ax.set_ylabel(label)
        ax.set_xticklabels([''] * len(ax.get_xticklabels()))

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.set_ticks_position('left')
        ax.xaxis.set_ticks_position('bottom')
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['left'].set_linewidth(1.5)
        ax.tick_params(width=1.5)

        # Expand ylim so brackets/text fit
        ax.set_ylim(y_min, y_max + y_step * 2.2)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight', transparent=True, dpi=400)
    plt.show()
    
    
def plot_with_without_post_proc_sr_6(df_path='merged_ablation_post_processing_results.csv', xx='mAP_pnsb', yy='mAP_nscb', show_legends=True):
    
    # Load the data
    df = pd.read_csv(df_path)
    df = df[df['source']=='source6']

    # Create a new column for the combination of sphering, mad_wholePlate, and harmony
    df['combination'] = df.apply(lambda row: f"{row['sphering']}_{row['mad_wholePlate']}_{row['harmony']}", axis=1)
    
    numeric_cols = ['mAP_nscb', 'mAP_pnsb', 'accuracy']
    # Compute the mean values across only these columns
    mean_df = df.groupby(['method', 'combination'])[numeric_cols].mean().reset_index()


#     # Compute the mean values for each combination of method and combination across all sources
#     mean_df = df.groupby(['method', 'combination']).mean().reset_index()

    # Function to get the max rows per method where at least one combination is True
    def get_max_rows_with_post_processing(df, group_col, value_col):
        # Filter rows where at least one post-processing step is True
        df_with_post_processing = df[df['combination'].str.contains('True')]
        return df_with_post_processing.loc[df_with_post_processing.groupby(group_col)[value_col].idxmax()]

    # Keep only the rows with the maximum values per method where at least one combination is True
    max_rows_with_post_processing = get_max_rows_with_post_processing(mean_df, 'method', 'mAP_nscb')

    # Filter the rows where all post-processing steps are False
    no_post_processing_rows = mean_df[mean_df['combination'] == 'False_False_False']

    # Combine the filtered rows
    filtered_df = pd.concat([max_rows_with_post_processing, no_post_processing_rows]).drop_duplicates().reset_index(drop=True)

    # Create a new column indicating "With post processing" or "Without post processing"
    def post_processing_label(combination):
        sphering, mad_wholePlate, harmony = combination.split('_')
        if sphering == 'True' or mad_wholePlate == 'True' or harmony == 'True':
            return 'With Post-processing'
        else:
            return 'Without Post-processing'

    filtered_df['post_processing'] = filtered_df['combination'].apply(post_processing_label)

    # Define custom color palette for the combinations
    palette = {
        'With Post-processing': '#98df8a',  # Green
        'Without Post-processing': '#ff9896'  # Red
    }

    # Define custom marker dictionary for the methods
    markers = {
        'iTPN HiViT-B16': 'o',
        'MAE ViT-B16': '*',
        'DINO ViT-B16': 's',
        'DINOv2 ViT-B16': 'D',
        'Cell Profiler': '^',
    }

    # Set the style and context for the plot
    sns.set(style="whitegrid", context="talk")

    # Create the plot
    plt.figure(figsize=(14, 8))  # Increased figure size for more space
    scatter = sns.scatterplot(data=filtered_df, x=xx, y=yy, hue='post_processing', style='method', palette=palette, markers=markers, s=500, edgecolor='w', linewidth=0.5, legend=show_legends)
    
        # After creating the plot and before saving/showing, add:
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)


    if show_legends:
        # Customize the legend
        handles, labels = scatter.get_legend_handles_labels()
        method_labels = [label for label in labels if label in markers.keys()]
        combination_labels = [label for label in labels if label not in markers.keys()]
        method_handles = [handle for handle, label in zip(handles, labels) if label in markers.keys()]
        combination_handles = [handle for handle, label in zip(handles, labels) if label not in markers.keys()]

        # Add legend for methods in the upper left corner
        method_legend = plt.legend(method_handles, method_labels, fontsize='20', loc='lower right', frameon=True, title=None)
        plt.gca().add_artist(method_legend)

        # Remove the "post_processing" and "methods" entries from the combination labels and handles if they exist
        unwanted_labels = ['post_processing', 'method']
        for unwanted in unwanted_labels:
            while unwanted in combination_labels:
                index = combination_labels.index(unwanted)
                combination_labels.pop(index)
                combination_handles.pop(index)

        # Define new markers for the second legend
        second_legend_markers = {
            'With Post-processing': 's',  # Circle
            'Without Post-processing': 's'  # Square
        }

        # Create custom legend handles for the second legend
        second_legend_handles = [Line2D([0], [0], marker=second_legend_markers[label], color='w', label=label, 
                                        markerfacecolor=palette[label], markersize=18) for label in combination_labels]

        # Add legend for post processing in the lower right corner
        post_processing_legend = plt.legend(second_legend_handles, combination_labels, fontsize='20', loc='upper left', frameon=True, title=None)
        plt.gca().add_artist(post_processing_legend)

    # Titles and labels
    if xx == 'mAP_pnsb':
        plt.xlabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=19, weight='bold')
    else:
        plt.xlabel(xx, fontsize=19, weight='bold')

    if yy == 'mAP_nscb':
        plt.ylabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=19, weight='bold')
    elif yy == 'accuracy':
        plt.ylabel('Accuracy', fontsize=19, weight='bold')
    else:
        plt.ylabel(yy, fontsize=19, weight='bold')

    # Adjust the grid and background
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.gca().set_facecolor('white')

    # Increase axis limits to provide more space for the legend
    plt.xlim(filtered_df[xx].min() * 0.85, filtered_df[xx].max() * 1.05)  # filtered_df[xx].min() * 0.95
    plt.ylim(filtered_df[yy].min() * 0.85, filtered_df[yy].max() * 1.05)  # filtered_df[yy].min() * 0.95

    plt.grid(False)
    
    # Show the plot
    plt.tight_layout()
    
    os.makedirs('illustrations/figure_02/', exist_ok=True)
    plt.savefig(f"illustrations/figure_02/figure_02_c_xx_{xx}_yy_{yy}_source_6.png", dpi=200, transparent=True)
    plt.show()

def Visualize_tSNE(df_tSNE, meta_2='', legend_2=True, s=50, fig_size=(5, 5), fig_name='tsne_plot',save_pth='illustrations/figure_02/tsne_plots/'):
    '''
        This function provides a scatter plot
        Takes a data frame that has both meta_data and precomputed tSNE features 
        meta_2 is the column name to color the tSNE map accordingly 
    '''
    
    # Create the scatter plot with legend enabled to extract handles and labels
    fig, ax = plt.subplots(figsize=fig_size)
    
    # Get the Seaborn "pastel" palette
    pastel_palette = sns.color_palette("pastel")
    pastel_palette_2 = sns.color_palette("pastel6")
    
    # Palette_2 = sns.color_palette("pastel", n_colors=len(df_tSNE[meta_2].unique()))
    Palette_2 = sns.color_palette([
     pastel_palette[1], 
     pastel_palette[2], 
     pastel_palette[3], 
     pastel_palette[4], 
     pastel_palette[5], 
     pastel_palette[6], 
     pastel_palette[7],
     '#f4c2c2', # Pastel Pink (custom)
    '#b5c58f', # Custom pastel olive color
     pastel_palette[8],
     pastel_palette[9],
     '#a1c9f4', # Pastel Blue (custom)
     '#ffdac1' # Pastel Coral (custom)
    ])
    
    scatter = sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend='full', palette=Palette_2, s=s, ax=ax)
    
    # Extract the legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)  # Close the figure to avoid displaying it

    # Sort the handles and labels in alphabetical order
    sorted_handles_labels = sorted(zip(labels, handles), key=lambda x: x[0])
    labels, handles = zip(*sorted_handles_labels)

    # Create the scatter plot without the legend
    fig, ax = plt.subplots(figsize=fig_size)
    
    sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend=False, palette=Palette_2, s=s, ax=ax, zorder=2)
    
    # Remove axis names
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # Remove axis and frame
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    
    # Ensure the axis limits are symmetric around zero and add margin
    x_min, x_max = df_tSNE['tSNE1'].min(), df_tSNE['tSNE1'].max()
    y_min, y_max = df_tSNE['tSNE2'].min(), df_tSNE['tSNE2'].max()
    max_range = max(abs(x_min), abs(x_max), abs(y_min), abs(y_max))
    margin = 0.05 * max_range  # Add 5% margin
    ax.set_xlim(-max_range - margin, max_range + margin)
    ax.set_ylim(-max_range - margin, max_range + margin)
    
    os.makedirs(os.path.dirname(save_pth), exist_ok=True)
    
    # Save the scatter plot
    plt.tight_layout()
    plt.savefig(f"{save_pth}/{fig_name}.png", dpi=300, transparent=True)
    plt.show()
    
    # Create a separate figure for the legend
    if legend_2:
        # Create a new figure for the legend
        fig_legend, ax_legend = plt.subplots(figsize=(5, 5))
        legend = ax_legend.legend(handles=handles, labels=labels, loc='center', markerscale=5, frameon=False,prop={'weight': 'bold'})
        ax_legend.axis('off')
        
        # Save the legend
        plt.tight_layout()
        plt.savefig("illustrations/figure_02/tsne_plots/legend.png", dpi=300, transparent=True)
        plt.show()

def Visualize_tSNE_HighlightedLabel_tg2(df_d, choose_column='compound_id', highlight_value='DMSO', s=1, save_pth='', num_clusters=13, save_legend=False, legend_pth='',cluster_name_annotation=True):
    '''
        This function plots a tSNE colored by the 'choose_column' with 'highlight_value' highlighted
    '''
    
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # Create the deep color palette based on the unique values in the chosen column
    unique_values = len(df_d[choose_column].unique())
    palette = sns.color_palette("deep", n_colors=15)
    
    palette_1 = sns.color_palette([
        palette[0],  
        palette[1], 
        palette[2], 
        palette[3], 
        palette[4], 
        palette[5], 
        palette[6], 
        palette[8],
        palette[9]
    ])
    
    df_d[choose_column] = df_d[choose_column].fillna('')
    if isinstance(highlight_value, list):
        well_idx = df_d.index[df_d[choose_column].isin(highlight_value)].tolist()
        highlight_palette = palette_1
        legend_flag = True
    else:
        well_idx = df_d.index[df_d[choose_column].str.contains(highlight_value, case=False)].tolist()
        highlight_palette = ['red']
        legend_flag = False
    df_sub = df_d.iloc[well_idx, :]

    # Temporarily create the scatter plot with legend enabled to extract handles and labels
    fig_temp, ax_temp = plt.subplots(figsize=(4, 4))
    scatter_temp = sns.scatterplot(x="tSNE1", y="tSNE2", data=df_sub, hue=choose_column, palette=highlight_palette, legend='full', s=4*s, ax=ax_temp)
    handles, labels = scatter_temp.get_legend_handles_labels()
    plt.close(fig_temp)  # Close the temporary figure to avoid displaying it

    # Visualize the main plot without the legend
    fig, ax = plt.subplots(figsize=(4, 4))

    # Plot
    sns.scatterplot(x="tSNE1", y="tSNE2", data=df_d, alpha=0.1, hue=choose_column, palette=['grey'], legend=False, s=s, ax=ax)
    sns.scatterplot(x="tSNE1", y="tSNE2", data=df_sub, hue=choose_column, alpha=1.0, ax=ax, palette=highlight_palette, legend=False, s=4*s)

    if legend_flag:
        highlight_value_string = 'multi-labels from column: ' + choose_column
    else:
        highlight_value = df_sub[choose_column].unique()
        highlight_value_string = highlight_value[0]

    # Remove grid, axis names, and frame
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('')
    ax.set_ylabel('')

    # Identify the biggest clusters and add text boxes
    cluster_counts = df_sub[choose_column].value_counts()
    biggest_clusters = cluster_counts.index[:num_clusters]  # Adjust the number of clusters as needed

    # Function to check if two bounding boxes overlap
    def is_overlapping(bbox1, bbox2):
        return not (bbox1.x1 < bbox2.x0 or bbox1.x0 > bbox2.x1 or bbox1.y1 < bbox2.y0 or bbox1.y0 > bbox2.y1)

    # Store the bounding boxes of text annotations
    text_bboxes = []

    for cluster in biggest_clusters:
        cluster_data = df_sub[df_sub[choose_column] == cluster]
        mean_x = cluster_data['tSNE1'].mean()
        mean_y = cluster_data['tSNE2'].mean()

        # Create a text annotation
        if cluster_name_annotation:
            text = ax.text(mean_x, mean_y, cluster, fontsize=11, fontweight='bold', bbox=dict(facecolor='white', alpha=0, edgecolor='none'))

            # Get the bounding box of the text annotation
            renderer = fig.canvas.get_renderer()
            bbox = text.get_window_extent(renderer).transformed(ax.transData.inverted())

        # Check for overlaps and adjust position if necessary
        step = 1.8 # Increased initial step size
        max_radius = 50  # Increased maximum radius for the spiral search

        # Spiral search pattern to find a non-overlapping position
        directions = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        for radius in range(1, max_radius + 1):
            for dx, dy in directions:
                new_x = mean_x + dx * step * radius
                new_y = mean_y + dy * step * radius
                if cluster_name_annotation:
                    text.set_position((new_x, new_y))
                    bbox = text.get_window_extent(renderer).transformed(ax.transData.inverted())
                    if not any(is_overlapping(bbox, other_bbox) for other_bbox in text_bboxes):
                        break
            else:
                continue
            break
        if cluster_name_annotation:
            # Add the bounding box to the list
            text_bboxes.append(bbox)

    if save_pth:
        os.makedirs(os.path.dirname(save_pth), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_pth, bbox_inches='tight', transparent=True, dpi=300)

    plt.show()

    # Save the legend separately if the flag is set
    if save_legend and legend_flag:
        fig_legend, ax_legend = plt.subplots(figsize=(5, 1))  # Adjust the height to make it horizontal
        ax_legend.legend(handles=handles, labels=labels, loc='center', markerscale=2.5, frameon=False, ncol=len(labels), prop={'weight': 'bold'})
        ax_legend.axis('off')

        if legend_pth:
            os.makedirs(os.path.dirname(legend_pth), exist_ok=True)
            plt.tight_layout()
            plt.savefig(legend_pth, bbox_inches='tight', transparent=True, dpi=400)

        plt.show()
        

def Visualize_tSNE_HighlightedLabel_tg2_dif_comp_marker(df_d, choose_column='compound_id', highlight_value='DMSO', s=1, save_pth='', num_clusters=13, save_legend=False, legend_pth='',cluster_name_annotation=True):
    '''
        This function plots a tSNE colored by the 'choose_column' with 'highlight_value' highlighted
    '''
    
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    # Create the deep color palette based on the unique values in the chosen column
    unique_values = len(df_d[choose_column].unique())
    palette = sns.color_palette("deep", n_colors=15)
    
    palette_1 = sns.color_palette([
        palette[0],  
        palette[1], 
        palette[2], 
        palette[3], 
        palette[4], 
        palette[5], 
        palette[6], 
        palette[8],
        palette[9]
    ])
    

    df_d[choose_column] = df_d[choose_column].fillna('')
    if isinstance(highlight_value, list):
        well_idx = df_d.index[df_d[choose_column].isin(highlight_value)].tolist()
        highlight_palette = palette_1
        legend_flag = True
    else:
        well_idx = df_d.index[df_d[choose_column].str.contains(highlight_value, case=False)].tolist()
        highlight_palette = ['red']
        legend_flag = False
    df_sub = df_d.iloc[well_idx, :]
    
    
    # Temporarily create the scatter plot with legend enabled to extract handles and labels
    fig_temp, ax_temp = plt.subplots(figsize=(4, 4))
    scatter_temp = sns.scatterplot(x="tSNE1", y="tSNE2", data=df_sub, hue=choose_column, palette=highlight_palette, legend='full', s=4*s, ax=ax_temp)
    handles, labels = scatter_temp.get_legend_handles_labels()
    plt.close(fig_temp)  # Close the temporary figure to avoid displaying it

    # Visualize the main plot without the legend
    fig, ax = plt.subplots(figsize=(4, 4))

    # Plot
    sns.scatterplot(x="tSNE1", y="tSNE2", data=df_d, alpha=0.1, hue=choose_column, palette=['grey'], legend=False, s=s, ax=ax)
    # sns.scatterplot(x="tSNE1", y="tSNE2", data=df_sub, hue=choose_column, alpha=1.0, ax=ax, palette=highlight_palette, legend=False, s=4*s)

    
    # Get unique targets and broad_samples
    targets = df_sub['target'].unique()
    try:
        broad_samples = df_sub['broad_sample'].unique()
    except KeyError:
        broad_samples = df_sub['Metadata_broad_sample'].unique()


    # Ensure palette_1 has enough colors
    if len(targets) > len(palette_1):
        # Generate a larger palette if needed
        palette_extended = sns.color_palette("hsv", len(targets))
    else:
        palette_extended = palette_1

    # Map targets to colors from palette_1
    target_color_map = {target: palette_extended[i] for i, target in enumerate(targets)}
    
    # Map broad_sample to markers
    markers = ['o', 's', 'D', '^', 'v', 'P', '*', 'X', 'H', 'd', '<', '>', 'p', 'h', '8']
    broad_sample_marker_map = {broad_sample: markers[i % len(markers)] for i, broad_sample in enumerate(broad_samples)}

    for broad_sample in broad_samples:
        try:
            subset = df_sub[df_sub['broad_sample'] == broad_sample]
        except KeyError:
            subset = df_sub[df_sub['Metadata_broad_sample'] == broad_sample]
        
        marker_shape = broad_sample_marker_map[broad_sample]
        sns.scatterplot(
            x='tSNE1',
            y='tSNE2',
            data=subset,
            hue=choose_column,
            palette=target_color_map,
            # style='broad_sample',  # optional, for legend
            markers={broad_sample: marker_shape},
            legend=False,
            s=s,
            marker=marker_shape,
            ax=ax
        )

    
    if legend_flag:
        highlight_value_string = 'multi-labels from column: ' + choose_column
    else:
        highlight_value = df_sub[choose_column].unique()
        highlight_value_string = highlight_value[0]

    # Remove grid, axis names, and frame
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('')
    ax.set_ylabel('')

    # Identify the biggest clusters and add text boxes
    cluster_counts = df_sub[choose_column].value_counts()
    biggest_clusters = cluster_counts.index[:num_clusters]  # Adjust the number of clusters as needed

    # Function to check if two bounding boxes overlap
    def is_overlapping(bbox1, bbox2):
        return not (bbox1.x1 < bbox2.x0 or bbox1.x0 > bbox2.x1 or bbox1.y1 < bbox2.y0 or bbox1.y0 > bbox2.y1)

    # Store the bounding boxes of text annotations
    text_bboxes = []

    for cluster in biggest_clusters:
        cluster_data = df_sub[df_sub[choose_column] == cluster]
        mean_x = cluster_data['tSNE1'].mean()
        mean_y = cluster_data['tSNE2'].mean()

        # Create a text annotation
        if cluster_name_annotation:
            text = ax.text(mean_x, mean_y, cluster, fontsize=11, fontweight='bold', bbox=dict(facecolor='white', alpha=0, edgecolor='none'))

            # Get the bounding box of the text annotation
            renderer = fig.canvas.get_renderer()
            bbox = text.get_window_extent(renderer).transformed(ax.transData.inverted())

        # Check for overlaps and adjust position if necessary
        step = 1.8 # Increased initial step size
        max_radius = 50  # Increased maximum radius for the spiral search

        # Spiral search pattern to find a non-overlapping position
        directions = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        for radius in range(1, max_radius + 1):
            for dx, dy in directions:
                new_x = mean_x + dx * step * radius
                new_y = mean_y + dy * step * radius
                if cluster_name_annotation:
                    text.set_position((new_x, new_y))
                    bbox = text.get_window_extent(renderer).transformed(ax.transData.inverted())
                    if not any(is_overlapping(bbox, other_bbox) for other_bbox in text_bboxes):
                        break
            else:
                continue
            break
        if cluster_name_annotation:
            # Add the bounding box to the list
            text_bboxes.append(bbox)

    if save_pth:
        os.makedirs(os.path.dirname(save_pth), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_pth, bbox_inches='tight', transparent=True, dpi=300)

    plt.show()

    # Save the legend separately if the flag is set
    if save_legend and legend_flag:
        fig_legend, ax_legend = plt.subplots(figsize=(5, 1))  # Adjust the height to make it horizontal
        ax_legend.legend(handles=handles, labels=labels, loc='center', markerscale=2.5, frameon=False, ncol=len(labels), prop={'weight': 'bold'})
        ax_legend.axis('off')

        if legend_pth:
            os.makedirs(os.path.dirname(legend_pth), exist_ok=True)
            plt.tight_layout()
            plt.savefig(legend_pth, bbox_inches='tight', transparent=True, dpi=400)

        plt.show()
        
        
################################################################################
# Figure 03.                                                                   #
################################################################################

def autopct_format(values):
    def my_format(pct):
        total = sum(values)
        absolute = int(round(pct * total / 100.0))
        return f'{pct:.1f}%\n({absolute})'
    return my_format

def get_meta_columns(df_d, key_v ='RAW_VALUE'):
    '''
        returns set of features
    '''
    meta_columns = [col for col in df_d.columns if key_v not in col] 
    return meta_columns

def get_melted_df(mAP_path,  mAP_Thr=0):
    df_mAP = pd.read_csv(mAP_path)
    targets_col = get_meta_columns(df_mAP, key_v='Metadata')
    melted_df = pd.melt(df_mAP, id_vars=['Metadata_Source', 'Metadata_method'], value_vars=targets_col, var_name='Targets', value_name='mAP')
    if mAP_Thr>0:
        melted_df = melted_df[melted_df['mAP'] >= mAP_Thr]
    return melted_df

def plot_all_pie_charts(mAP_path, mAP_Thr=0.75, SSL_Col='', CP_Col='', print_specific_targets=False, save_pth=''):
    """
    Plots pie charts showing the overlap and distinction between two DataFrame columns for each source.
    
    Parameters:
    mAP_path: path to pre-computed mAP values per target/perturbation.
    mAP_Thr: retrieve targets/perturbations with mAP>=mAP_Thr
    SSL_Col (str): The name of the ssl column.
    CP_Col (str): The name of the cell_profiler column.
    """
    
    # Set global font to Helvetica
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    melted_df = get_melted_df(mAP_path, mAP_Thr=mAP_Thr)
    
    # Filter sources that exist in both SSL_Col and CP_Col
    sources = melted_df['Metadata_Source'].unique()
    valid_sources = []
    for source_id in sources:
        methods = melted_df[melted_df['Metadata_Source'] == source_id]['Metadata_method'].unique()
        if SSL_Col in methods and CP_Col in methods:
            valid_sources.append(source_id)
    
    # Sort the sources in natural order
    valid_sources = natsorted(valid_sources)
    
    num_sources = len(valid_sources)
    
    # Create a figure and a grid of subplots
    fig, axs = plt.subplots(1, num_sources, figsize=(16.5, 4.5))  # Adjust size as needed
    if num_sources == 1:
        axs = [axs]  # Ensure axs is iterable if there's only one subplot
    
    for i, source_id in enumerate(valid_sources):
        df_melted_src = melted_df[melted_df['Metadata_Source'] == source_id].reset_index() 
        
        # Calculate the overlap and distinction
        set_col1 = set(df_melted_src[df_melted_src.Metadata_method==SSL_Col].Targets.values)
        set_col2 = set(df_melted_src[df_melted_src.Metadata_method==CP_Col].Targets.values)
        common_values = set_col1.intersection(set_col2)
        distinct_col1 = set_col1 - set_col2  # SSL-Specific
        distinct_col2 = set_col2 - set_col1  # ACP-Specific
        
        # Prepare data for the pie chart
        labels = ['Common hits',  SSL_Col,  CP_Col]
        sizes = [len(common_values), len(distinct_col1), len(distinct_col2)]
        colors = ['#ff9999','#66b3ff','#99ff99']
        explode = (0.1, 0, 0)  # explode the first slice (Common Values)
        
        wedges, texts, autotexts = axs[i].pie(sizes, explode=explode, colors=colors, autopct=autopct_format(sizes),
                                              shadow=True, startangle=140)
        axs[i].axis('equal')
        # axs[i].set_title(f'{source_id}', fontsize=20)
        
        # Adjust font size for readability
        for autotext in autotexts:
            autotext.set_fontsize(14)
            autotext.set_fontweight('bold')
    
    # Add a common legend
    # fig.legend(wedges, labels, loc='upper center', ncol=3, fontsize=12)
    
    # Adjust layout to make room for the legend
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    
    # Save the figure without labels
    if save_pth:
        os.makedirs(os.path.dirname(save_pth), exist_ok=True)
        plt.savefig(save_pth, format='svg', bbox_inches='tight', dpi=300, transparent=True)
    
    plt.tight_layout(rect=[0, 0, 1, 0.9])  # Adjust layout to make room for the legend
    plt.show()

def create_ssl_bar_plots(mAP_results, CP_Col, ssl_methods, thresholds,fig_name):
    # Set the default font properties
    plt.rcParams.update({
        'font.weight': 'bold',
        'font.size': 24,  
        'axes.labelweight': 'bold',
        'axes.titlesize': 24,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 24,
        'ytick.labelsize': 24,
    })
    
    sns.set(style="whitegrid")

    # Initialize dictionaries to store data for all thresholds and methods
    common_bars = {method: [] for method in ssl_methods}
    distinct_col1_bars = {method: [] for method in ssl_methods}
    distinct_col2_bars = {method: [] for method in ssl_methods}

    for thr in thresholds:
        df = mAP_results[thr]
        for method in ssl_methods:
            # Calculate the overlap and distinction
            set_col1 = set(df[df.Metadata_method == method].Targets.values)
            set_col2 = set(df[df.Metadata_method == CP_Col].Targets.values)

            common_values = set_col1.intersection(set_col2)
            distinct_col1 = set_col1 - set_col2  # SSL-Specific
            distinct_col2 = set_col2 - set_col1  # ACP-Specific
            
            # Calculate lengths
            len_common = len(common_values)
            len_distinct_col1 = len(distinct_col1)
            len_distinct_col2 = len(distinct_col2)
            
            # Append data to lists
            common_bars[method].append(len_common)
            distinct_col1_bars[method].append(len_distinct_col1)
            distinct_col2_bars[method].append(len_distinct_col2)

    # Create subplots for each SSL method in a single column
    fig, axes = plt.subplots(len(ssl_methods), 1, figsize=(7, 12), sharex=True)

    # Define the height of each bar and the positions
    bar_height = 0.7
    index = np.arange(len(thresholds))

    # Determine the maximum value for the x-axis to ensure all subplots share the same scale
    max_value = max([max(common_bars[method]) + max(distinct_col1_bars[method]) + max(distinct_col2_bars[method]) for method in ssl_methods])

    for i, method in enumerate(ssl_methods):
        ax = axes[i]  # Get the specific subplot for this method
        
        # Plot the stacked bars for this method
        ax.barh(index, common_bars[method], bar_height, label='Common', color='#ff9999')
        ax.barh(index, distinct_col2_bars[method], bar_height, left=common_bars[method], label='ACP-Specific', color='#99ff99')
        ax.barh(index, distinct_col1_bars[method], bar_height, left=[i+j for i,j in zip(common_bars[method], distinct_col2_bars[method])], label='SSL-Specific', color='#66b3ff')
        
        # Set the y-axis labels and positions
        ax.set_yticks(index)
        ax.set_yticklabels([f'{thr:.2f}' for thr in thresholds])
        
        # Remove x-axis ticks for all subplots except the last one
        if i < len(ssl_methods) - 1:
            ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        
        # Remove the legend and the frame
        ax.legend().set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        
        ax.grid(False)
        
        # Set the x-axis limits to be the same for all subplots
        ax.set_xlim(0, max_value)

    # Rotate y-axis labels for better readability
    for ax in axes:
        plt.sca(ax)
        plt.yticks(rotation=0)
            # After creating the plot and before saving/showing, add:
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)

    # Increase the space between subplots
    plt.tight_layout(pad=0.0, h_pad=2.0)
    os.makedirs(os.path.dirname(fig_name), exist_ok=True)
    # Save the figure with a transparent background
    plt.savefig(fig_name,dpi=400, transparent=True)

    plt.show()
    
# Function to find overlap and differences
def find_overlap_and_diff(df, methods, top_10=False, based_on='Targets'):
    targets = {}
    
    for method in methods:
        df_method = df[df['Metadata_method'] == method]
        
        if top_10:
            df_method = df_method.nlargest(20, 'mAP')
        
        targets[method] = set(df_method[based_on])
    
    return targets

# Modified get_combinations function to include target names
def get_combinations(targets, methods):
    comb_dict = {}
    all_targets = set(chain.from_iterable(targets.values()))
    
    for target in all_targets:
        presence = tuple((method in targets and target in targets[method]) for method in methods)
        if presence not in comb_dict:
            comb_dict[presence] = {'count': 0, 'targets': []}
        comb_dict[presence]['count'] += 1
        comb_dict[presence]['targets'].append(target)
    
    return comb_dict

def create_violin_plot_models(data_path, methods, output_path, threshold=0.75):

    # Load the data
    melted_df = pd.read_csv(data_path)

    # Filter the data to include only the specified methods
    melted_df = melted_df[melted_df['Metadata_method'].isin(methods)]

    # Define a custom pastel color palette
    custom_palette = {
        'CellProfiler': sns.color_palette("pastel")[1],
        'MAE ViT-B16': sns.color_palette("pastel")[3],
        'iTPN HiViT-B16': sns.color_palette("pastel")[2],
        'DINO ViT-B16': sns.color_palette("pastel")[4],
        'DINOv2 ViT-B16': sns.color_palette("pastel")[0]
    }

    plt.style.use('seaborn-poster')

    plt.rcParams.update({
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
    })

    fig, ax = plt.subplots(figsize=(12, 5))

    # Violin plot
    sns.violinplot(
        data=melted_df,
        x='Metadata_method',
        y='mAP',
        order=methods,
        palette=custom_palette,
        cut=0,
        ax=ax
    )

    # Median values
    medians = melted_df.groupby('Metadata_method')['mAP'].median().reindex(methods)

    # Black points for medians
    sns.pointplot(
        data=melted_df,
        x='Metadata_method',
        y='mAP',
        order=methods,
        estimator='median',
        errorbar=None,
        color='black',
        markers='o',
        linestyles='',
        ax=ax
    )

    # Adjust size of median markers
    for line in ax.lines:
        line.set_markersize(6)

    # Add line connecting violin medians
    ax.plot(
        range(len(methods)),
        medians.values,
        color='black',
        linewidth=1.5,
        zorder=4
    )

    # Calculate p-values between CellProfiler and other methods
    p_values = {}
    cell_profiler_data = melted_df[melted_df['Metadata_method'] == 'CellProfiler']['mAP']

    for method in methods:
        if method != 'CellProfiler':
            method_data = melted_df[melted_df['Metadata_method'] == method]['mAP']
            _, p_value = ttest_ind(cell_profiler_data, method_data)
            p_values[('CellProfiler', method)] = p_value

    # Annotate plot with p-values
    y_max = melted_df['mAP'].max()
    y_min = melted_df['mAP'].min()
    y_step = (y_max - y_min) * 0.05 if y_max > y_min else 0.02

    for (method1, method2), p_value in p_values.items():
        x1, x2 = methods.index(method1), methods.index(method2)
        y, h = y_max + y_step, y_step

        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, color='black')

        p_text = f"{p_value:.2e}"
        ax.text(
            (x1 + x2) * 0.5,
            y + h,
            p_text,
            ha='center',
            va='bottom',
            color='black',
            fontsize=12,
            # fontweight='bold'
        )

        y_max += y_step * 2

    # Y-axis limits and ticks
    ax.set_ylim(0.7, y_max + y_step * 2)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])

    # Labels
    ax.set_xlabel('')   # remove x label "Model"
    ax.set_ylabel('mAP PNSB')

    # Make x tick labels bold
    for tick in ax.get_xticklabels():
        tick.set_fontweight('bold')

    # Style adjustments
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    ax.tick_params(width=1.5)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight',dpi=400, transparent=True)
    plt.show()
    
################################################################################
# Figure 04.                                                                   #
################################################################################


def autopct_format(values):
    def my_format(pct):
        total = sum(values)
        absolute = int(round(pct * total / 100.0))
        return f'{pct:.1f}%\n({absolute})'
    return my_format

def get_meta_columns(df_d, key_v ='RAW_VALUE'):
    '''
        returns set of features
    '''
    meta_columns = [col for col in df_d.columns if key_v not in col] 
    return meta_columns

def get_melted_df_cpg0036(df_mAP, mAP_Thr=0.2):

    # Identify MOA columns (everything except id_vars)
    id_vars = ['Location', 'Method']
    targets_col = [c for c in df_mAP.columns if c not in id_vars]

    melted_df = pd.melt(
        df_mAP,
        id_vars=id_vars,
        value_vars=targets_col,
        var_name='Broad_MOA_list',
        value_name='mean_average_precision'
    )

    # Convert to numeric, coercing "" (and any non-numeric) to NaN
    melted_df['mean_average_precision'] = pd.to_numeric(
        melted_df['mean_average_precision'], errors='coerce'
    )

    # Apply threshold if requested
    if mAP_Thr > 0:
        melted_df = melted_df[melted_df['mean_average_precision'] >= mAP_Thr]

    # Optional: drop rows where value is NaN (i.e., empty cells)
    melted_df = melted_df.dropna(subset=['mean_average_precision']).reset_index(drop=True)

    return melted_df

def plot_all_pie_charts(
    mAP_path,
    mAP_Thr=0.2,
    SSL_Col='',
    CP_Col='',
    print_specific_targets=False,
    save_pth='',
    require_both=False
):
    """
    Plot pie charts for HepG2 MoA retriveal on CPG0036 dataset.
    """

    plt.rcParams['font.family'] = 'DejaVu Sans'

    melted_df = get_melted_df_cpg0036(mAP_path, mAP_Thr=mAP_Thr)

    # Normalize names if needed
    rename_map = {
        "Metadata_Location": "Location",
        "Metadata_Source": "Location",
        "Metadata_method": "Method",
        "Metadata_Method": "Method",
    }
    melted_df = melted_df.rename(columns={k:v for k,v in rename_map.items() if k in melted_df.columns})

    # Validate expected columns
    for col in ["Location", "Method", "Broad_MOA_list"]:
        if col not in melted_df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Determine valid sources
    valid_sources = []
    for src in melted_df["Location"].unique():
        methods = set(melted_df[melted_df["Location"] == src]["Method"])
        if require_both:
            if SSL_Col in methods and CP_Col in methods:
                valid_sources.append(src)
        else:
            if CP_Col in methods:      # SSL optional
                valid_sources.append(src)

    valid_sources = natsorted(valid_sources)

    n = len(valid_sources)
    fig, axs = plt.subplots(1, n, figsize=(4*n, 4.5))
    if n == 1:
        axs = [axs]
        
    valid_sources = ['FMP','MEDINA', 'IMTM', 'USC']
    print(valid_sources)
    for i, src in enumerate(valid_sources):

        df_src = melted_df[melted_df["Location"] == src]

        set_ssl = set(df_src[df_src["Method"] == SSL_Col]["Broad_MOA_list"])
        set_cp  = set(df_src[df_src["Method"] == CP_Col ]["Broad_MOA_list"])

        common = set_ssl & set_cp
        ssl_only = set_ssl - set_cp
        cp_only  = set_cp  - set_ssl

        sizes = [len(common), len(ssl_only), len(cp_only)]
        colors = ['#ff9999','#66b3ff','#99ff99']

        # --- ORIGINAL STYLE LOOK HERE ---
        explode = (0.06, 0, 0)     # ← Like original
        shadow  = True           # ← 3D effect exactly like before

        wedges, texts, autotexts = axs[i].pie(
            sizes,
            explode=explode,
            colors=colors,
            autopct=autopct_format(sizes),
            shadow=shadow,           # 3D look
            startangle=140
        )

        axs[i].axis("equal")        # round pie, identical size

        for t in autotexts:
            t.set_fontsize(24)
            t.set_fontweight("bold")

        # No title (your request)

    plt.tight_layout()

    if save_pth:
        os.makedirs(os.path.dirname(save_pth), exist_ok=True)
        plt.savefig(save_pth, format="svg", dpi=300, transparent=True)

    plt.show()
    
def prepare_df_for_pie_chart(copairs_map_df):
    """
    Function to prepare copairs dataframe for the pie chart.
    """
    copairs_map_df_filtered = copairs_map_df[copairs_map_df['below_corrected_p']==True].reset_index(drop=True)
    copairs_map_df_filtered = copairs_map_df_filtered[['Broad_MOA_list','mean_average_precision','Location','Method']]

    df = copairs_map_df_filtered.copy()

    # Standardize column names & strip whitespace
    df.columns = df.columns.str.strip()
    for col in ["Broad_MOA_list", "Location", "Method"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Pivot
    wide = (
        df.pivot_table(
            index=["Location", "Method"],
            columns="Broad_MOA_list",
            values="mean_average_precision",
            aggfunc="first",  # or 'mean', 'max', etc.
        )
        .reset_index()
    )

    # Remove pivoted column name
    wide = wide.rename_axis(None, axis=1)

    # Order MOA columns alphabetically and keep Location/Method first
    moa_cols = sorted([c for c in wide.columns if c not in ["Location", "Method"]])
    wide = wide[["Location", "Method"] + moa_cols]

    # >>> Ensure empty strings instead of NaN <<<
    df_ready_for_pie_chart = wide.where(pd.notna(wide), "")   # replaces NaN with ""
    
    return df_ready_for_pie_chart
        
        
def _abbrev(moa: str) -> str:
    if pd.isna(moa):
        return moa
    moa = str(moa)
    if moa in moa_abbrev_map:
        return moa_abbrev_map[moa]

    # Generic fallbacks (only used for labels outside your focus set)
    low = moa.lower().strip()

    # Common patterns
    if low.endswith(' inhibitor'):
        # e.g., "MEK inhibitor" -> "MEKi"
        base = moa[:-len(' inhibitor')].strip()
        return f"{base}i"
    if low.endswith(' antagonists') or low.endswith(' antagonist'):
        # e.g., "histamine receptor antagonist" -> "HRA" already mapped, but generic form:
        return ''.join([w[0].upper() for w in moa.split() if w[0].isalpha()])
    if 'tyrosine kinase' in low and 'receptor' in low:
        return 'TKI'

    # Default: acronym from capitals
    acro = ''.join([w[0].upper() for w in moa.split() if w and w[0].isalpha()])
    return acro if acro else moa
        
def compare_consistency_ssl_cp(df_con_cp=None, df_con_ssl=None, target_col='Broad_MOA', print_results=False):
    '''
        Compare Consistency Retrieval between CellProfiler & SSL 
    '''
    #---Step1. Get unique MOAs from each table with the filter applied
    cp_moas = df_con_cp.loc[df_con_cp.below_corrected_p==True, target_col].dropna().unique()
    ssl_moas = df_con_ssl.loc[df_con_ssl.below_corrected_p==True, target_col].dropna().unique()

    #---Step2. Union
    union_moas = set(cp_moas).union(set(ssl_moas))

    #---Step3. Differences
    only_in_cp  = set(cp_moas) - set(ssl_moas)
    only_in_ssl = set(ssl_moas) - set(cp_moas)

    #---Step4. Print
    str_name = target_col.split('_')[1]
    if print_results:
        print(f'#{str_name} significantly retrieved by cellProfiler = {len(cp_moas)} and by SSL = {len(ssl_moas)}')
        print(f'CellProfiler-Specific {str_name}: {only_in_cp}')
        print(f'SSL-Specific {str_name}: {only_in_ssl}')
        print('>>>>>>>>>>Performance mean mAP: ')

    #---Step5. show mean mAP
    retrieved_moa_list = union_moas
    for my_moa in retrieved_moa_list:
        v_cp = df_con_cp.loc[df_con_cp[target_col] == my_moa, 'mean_average_precision'].unique()
        v_ssl = df_con_ssl.loc[df_con_ssl[target_col] == my_moa, 'mean_average_precision'].unique()
        if print_results:
            print(f"mean mAP for {my_moa}: cp = {v_cp} and ssl = {v_ssl}")
    return list(union_moas), list(only_in_cp), list(only_in_ssl)

def plot_cross_site_moa_heatmap_rotated(
    lab_moas,
    labs=("FMP", "IMTM", "MEDINA", "USC"),
    min_labs=2,
    order_moas=True,
    moa_col_width=0.20,
    lab_row_height=0.4,
    base_w=4.0,
    base_h=1.8,
    dpi=220,
    x_font=7,
    y_font=8,
    x_fontweight="bold",   # make MOA tick labels bold
    y_fontweight="bold",   # make Lab tick labels bold
    legend_font=8,
    legend_title_font=9,
    bold_legend=False,     # optional bold legend labels
    title="MOA retrieval state per lab",
    show_legend=True,
    show=True,
    cell_borders=True,
    border_color="#bdbdbd",
    border_width=1.0,      # thicker grid inside
    grid_matches_absent=True,  # NEW: grid color equals "absent" color
    moa_tick_rotation=90,
    lab_tick_rotation=0,
    legend_outside=True,
    save_path='tmp.svg',
):
    """
    Rotated categorical heatmap:
      x-axis = MOA
      y-axis = Lab

    Uses YOUR definitions:
      overlap = union - cp - ssl
    """
    # --- Ensure we preserve the exact lab order provided by the caller
    if labs is None:
        labs = list(lab_moas.keys())
    else:
        labs = list(labs)
        missing = [lab for lab in labs if lab not in lab_moas]
        if missing:
            raise ValueError(f"The following labs are missing from lab_moas: {missing}")

    # --- Build sets (your definitions) in the caller-specified order
    cp_only  = {lab: set(lab_moas[lab]["cp"])    for lab in labs}
    ssl_only = {lab: set(lab_moas[lab]["ssl"])   for lab in labs}
    union    = {lab: set(lab_moas[lab]["union"]) for lab in labs}
    overlap  = {lab: (union[lab] - cp_only[lab] - ssl_only[lab]) for lab in labs}

    # --- Deterministic MOA order (union across labs)
    all_moas = sorted(set().union(*[union[lab] for lab in labs]))

    def state(moa, lab):
        if moa in cp_only[lab]:
            return "cp_only"
        if moa in ssl_only[lab]:
            return "ssl_only"
        if moa in overlap[lab]:
            return "overlap"
        return "absent"

    # state_df: rows=MOA, cols=Lab
    state_df = pd.DataFrame(
        {lab: [state(m, lab) for m in all_moas] for lab in labs},
        index=all_moas
    )

    # --- Filter MOAs by presence in >= min_labs labs
    counts = state_df.apply(lambda r: r.value_counts(), axis=1).fillna(0).astype(int)
    for c in ["cp_only", "ssl_only", "overlap", "absent"]:
        if c not in counts.columns:
            counts[c] = 0

    counts["present"] = counts["cp_only"] + counts["ssl_only"] + counts["overlap"]
    counts["cp_support"]  = counts["cp_only"]  + counts["overlap"]
    counts["ssl_support"] = counts["ssl_only"] + counts["overlap"]
    keep = (counts["cp_support"] >= min_labs) | (counts["ssl_support"] >= min_labs)
    state_df_f = state_df.loc[keep].copy()
    counts_f = counts.loc[keep].copy()

    # --- Optional ordering of MOAs (does NOT touch lab order)
    if order_moas and len(state_df_f) > 0:
        order = counts_f.sort_values(
            ["present", "overlap", "cp_only", "ssl_only"],
            ascending=False
        ).index
        state_df_f = state_df_f.loc[order]
        counts_f = counts_f.loc[order]

    # --- Encode categories
    enc = {"absent": 0, "cp_only": 1, "ssl_only": 2, "overlap": 3}
    plot_mat = state_df_f.replace(enc).astype(int)

    # ROTATE: rows=Lab (in provided order), cols=MOA
    plot_mat_rot = plot_mat.T
    n_labs, n_moas = plot_mat_rot.shape

    # --- Discrete colormap
    colors = ["#f0f0f0", "#99ff99", "#66b3ff", "#ff9999"]  # [absent, cp_only, ssl_only, overlap]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    # Decide the effective grid color
    effective_border_color = colors[0] if (grid_matches_absent and cell_borders) else border_color

    # --- Figure size
    fig_w = max(6.0, base_w + moa_col_width * max(n_moas, 1) + (2.0 if (show_legend and legend_outside) else 0.0))
    fig_h = max(2.5, base_h + lab_row_height * max(n_labs, 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    # --- Heatmap
    hm = sns.heatmap(
        plot_mat_rot,
        ax=ax,
        cmap=cmap,
        norm=norm,
        cbar=False,
        linewidths=(border_width if cell_borders else 0),
        linecolor=(effective_border_color if cell_borders else None),
        square=False
    )

    # --- Avoid renderer hairlines; enforce border style
    quad = ax.collections[0]
    quad.set_antialiased(False)
    if cell_borders:
        quad.set_edgecolor(effective_border_color)
        quad.set_linewidth(border_width)

    # --- Ticks at cell centers
    ax.set_xticks(np.arange(n_moas) + 0.5)
    ax.set_xticklabels(
        plot_mat_rot.columns,
        rotation=moa_tick_rotation,
        fontsize=x_font,
        fontweight=x_fontweight,
        ha=("right" if moa_tick_rotation else "center")
    )
    ax.set_yticks(np.arange(n_labs) + 0.5)
    ax.set_yticklabels(
        plot_mat_rot.index,
        rotation=lab_tick_rotation,
        fontsize=y_font,
        fontweight=y_fontweight
    )
    # Redundant ensure (some backends override)
    for lbl in ax.get_xticklabels():
        lbl.set_fontweight(x_fontweight)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight(y_fontweight)

    # Clean axes
    ax.grid(False)
    ax.minorticks_off()
    ax.tick_params(axis="x", top=False, bottom=True, labeltop=False, labelbottom=True, length=0)
    ax.tick_params(axis="y", left=True, right=False, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Legend
    if show_legend:
        legend_patches = [
            mpatches.Patch(color=colors[0], label="absent"),
            mpatches.Patch(color=colors[1], label="CellProfiler"),
            mpatches.Patch(color=colors[2], label="SSL (DINO ViT-B16)"),
            mpatches.Patch(color=colors[3], label="Common Hits"),
        ]
        if legend_outside:
            leg = ax.legend(
                handles=legend_patches,
                title="State",
                fontsize=legend_font,
                title_fontsize=legend_title_font,
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                frameon=False,
                labelspacing=0.4,
                handlelength=1.2,
                handletextpad=0.4
            )
        else:
            leg = ax.legend(
                handles=legend_patches,
                title="State",
                fontsize=legend_font,
                title_fontsize=legend_title_font,
                loc="upper right",
                frameon=False
            )
        if bold_legend and leg is not None:
            for text in leg.get_texts():
                text.set_fontweight("bold")
            if leg.get_title():
                leg.get_title().set_fontweight("bold")

    plt.tight_layout()
    if show:
        plt.show()
    
    fig.savefig(save_path, bbox_inches="tight")
    return plot_mat_rot


def plot_delta_bars(
    df: pd.DataFrame,
    moas_order=None,
    delta_col: str = "Delta_SSL_minus_CP_%",
    moa_col: str = "Broad_MOA_label",
    outpath: str = "moa_delta_bars.svg",
    title: str = "Δ(SSL − CP) by MOA",
    bar_color_pos: str = "#66b3ff",
    bar_color_neg: str = "#99ff99",
    # --- axis break & guides (given in PERCENT units if scale_to_unit=False) ---
    break_low: float = 17.0,
    break_high: float = 29.0,
    guide_alpha: float = 0.35,
    guide_lw: float = 0.5,
    lines_step: float = 5.0,
    # --- layout tweaks ---
    fig_h: float = 2.6,
    top_panel_ratio: float = 0.55,
    # --- Y tick styling ---
    y_tick_fontsize: int = 10,
    y_tick_weight: str = "bold",
    # --- bar style ---
    bar_width: float = 1.0,
    # --- scaling ---
    scale_to_unit: bool = True,  # NEW: if True, interpret input as % and plot in 0–1
):
    """
    Delta bars for the exclusive MoAs on cpg0036
    """
    # Order handling
    if moas_order is None:
        moas_order = list(df[moa_col])
    else:
        moas_order = [m for m in moas_order if m in set(df[moa_col])]

    # Extract and (optionally) scale values
    x_raw = df.set_index(moa_col).loc[moas_order, delta_col].astype(float)
    if scale_to_unit:
        x = x_raw / 100.0
        _break_low = break_low / 100.0
        _break_high = break_high / 100.0
        _lines_step = lines_step / 100.0
    else:
        x = x_raw.copy()
        _break_low = break_low
        _break_high = break_high
        _lines_step = lines_step

    n = len(x)
    fig_w = max(12, 0.38 * n)
    height_ratios = [top_panel_ratio, 2.0]  # top : bottom

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(fig_w, fig_h),
        gridspec_kw={'height_ratios': height_ratios}
    )

    colors_list = [bar_color_pos if (v >= 0) else bar_color_neg for v in x]
    x_positions = np.arange(n)

    # Draw bars on both axes
    ax_bot.bar(x_positions, x.values, color=colors_list, width=bar_width, align='center')
    ax_top.bar(x_positions, x.values, color=colors_list, width=bar_width, align='center')

    # Zero line on both axes
    ax_bot.axhline(0, color='black', linewidth=1)
    ax_top.axhline(0, color='black', linewidth=1)

    # Common x limits, no margins
    for ax in (ax_top, ax_bot):
        ax.set_xlim(-0.5, n - 0.5)
        ax.margins(x=0)

    # Thin horizontal guides only
    for ax in (ax_top, ax_bot):
        ax.grid(False)
        ax.yaxis.set_major_locator(MultipleLocator(_lines_step))
        ax.yaxis.grid(True, linestyle='-', linewidth=guide_lw, alpha=guide_alpha)
        ax.xaxis.grid(False)

        # Remove spines
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Remove X ticks/labels
        ax.set_xticks([])
        ax.tick_params(axis='x', which='both', length=0, labelbottom=False)

        # Bold & sized Y ticks
        ax.tick_params(axis='y', labelsize=y_tick_fontsize)
        for ticklab in ax.get_yticklabels():
            ticklab.set_fontweight(y_tick_weight)

    ymin = min(0, np.nanmin(x.values))
    ymax = np.nanmax(x.values)

    if ymax <= _break_high:
        ax_top.set_visible(False)
        ax = ax_bot
        ax.set_ylim(ymin, max(_break_high, ymax) * 1.05)

        # Re-ensure styling in single-axis mode
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis='x', which='both', length=0, labelbottom=False)
        ax.tick_params(axis='y', labelsize=y_tick_fontsize)
        for ticklab in ax.get_yticklabels():
            ticklab.set_fontweight(y_tick_weight)

        ax.set_xlim(-0.5, n - 0.5)
        ax.margins(x=0)

    else:
        # Bottom shows from ymin to _break_low, top from _break_high to ymax
        ax_bot.set_ylim(ymin, _break_low)
        ax_top.set_ylim(_break_high, ymax * 1.05)

        # Diagonal slashes to indicate the break
        d = .015
        kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False, linewidth=1)
        ax_top.plot((-d, +d), (-d, +d), **kwargs)
        ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)

        kwargs = dict(transform=ax_bot.transAxes, color='k', clip_on=False, linewidth=1)
        ax_bot.plot((-d, +d), (1 - d, 1 + d), **kwargs)
        ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    # Optional: a title (kept off as before)
    # fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight', transparent=True)
    plt.show()
    plt.close(fig)

    return x


# ---------- Helper(s) ----------
def _load_consistency_df(kind: str, location: str, ssl_name: str, cellType: str) -> pd.DataFrame:
    """
    kind: 'ssl' or 'cp'
    """
    base = "/nfs/talbuqu1/results/jump_cp_results/cpg0036_NSCB_multilabel/moa_toxic_filtered"
    if kind == "ssl":
        fn = f"target_maps_NSCB_multilabel_cpg0036_{ssl_name}_vit_base_b16_crop_480_{location}_{cellType}_with_pp.pkl"
    elif kind == "cp":
        fn = f"target_maps_NSCB_multilabel_cpg0036_cellprofiler_{location}_{cellType}_with_pp.pkl"
    else:
        raise ValueError("kind must be 'ssl' or 'cp'")
    p = Path(base) / fn
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")
    return pd.read_pickle(p)

def _mean_map_over_locations(select_moa: str):
    """
    Returns (cp_mean_percent, ssl_mean_percent) for a given MOA averaged across locations.
    Uses the same selection and `.unique()` MAP extraction as your print loop.
    """
    results_cp = []
    results_ssl = []
    for loc in locations:
        df_ssl = _load_consistency_df("ssl", loc, ssl_name, cellType)
        df_cp  = _load_consistency_df("cp",  loc, ssl_name, cellType)

        # Filter for the MOA and take unique MAP values, as in your snippet
        map_values_ssl = df_ssl[df_ssl.Broad_MOA_list == select_moa].mean_average_precision.unique()
        map_values_cp  = df_cp [df_cp .Broad_MOA_list == select_moa].mean_average_precision.unique()

        # Collect (arrays) to concatenate later
        results_ssl.append(map_values_ssl)
        results_cp.append(map_values_cp)

    # Average across all concatenated values and convert to %
    cp_mean  = float(np.mean(np.concatenate(results_cp )) * 100) if len(results_cp ) else np.nan
    ssl_mean = float(np.mean(np.concatenate(results_ssl)) * 100) if len(results_ssl) else np.nan
    return (cp_mean, ssl_mean)

def expand_moa_series(s, mapping, keep_unmapped=True):
    """
    s: pandas Series, pandas Index, or Python list of MOA abbreviations
    mapping: dict or Series mapping long MOA strings -> abbreviations
    keep_unmapped:
      True  -> leave as-is if not found in reverse mapping
      False -> set to NaN / None if not found
    Returns:
      Same type as input (Series -> Series, list -> list, Index -> Index)
    """
    # Track original type
    input_was_list = isinstance(s, list)
    input_was_index = isinstance(s, pd.Index)
    input_was_series = isinstance(s, pd.Series)

    # Keep original Index name if any
    index_name = s.name if input_was_index else None

    # Normalize to Series for processing (avoid Index.map returning an Index)
    if input_was_list:
        s = pd.Series(s)
    elif input_was_index:
        # Use a simple RangeIndex to keep positional alignment clean
        s = pd.Series(s.tolist())

    # Ensure dict-like and build reverse mapping (abbr -> long)
    if isinstance(mapping, pd.Series):
        mapping = mapping.to_dict()

    reverse = {}
    for long_name, abbr in mapping.items():
        reverse.setdefault(abbr, long_name)  # first-come-wins if duplicates

    # Map on Series (guaranteed)
    out = s.map(reverse)

    if keep_unmapped:
        # Fill unmapped with original values elementwise
        out = out.fillna(s)

    # Convert back to original type
    if input_was_list:
        return [None if (isinstance(x, float) and pd.isna(x)) else x for x in out.tolist()]
    elif input_was_index:
        # Convert Series back to Index; preserve name
        return pd.Index(out.tolist(), name=index_name)
    else:
        # Already a Series
        return out
    
################################################################################
# Figure extended data 01.                                                     #
################################################################################

def plot_cosine_heatmap(ax, method_df, heatmap_on='target', show_colorbar=True, absolute_cs=True, show_yticks=True):
    if heatmap_on == 'Metadata_batch_id':
        columns_to_keep = [col for col in method_df.columns if 'RAW_VALUE' in col or col in ['target', 'pert_iname','moa', 'Metadata_batch_id','broad_sample']]
        filtered_df = method_df[columns_to_keep].reset_index(drop=True)
        
    # Group by 'target' and calculate the mean of the RAW_VALUE columns
    raw_value_columns = [col for col in filtered_df.columns if 'RAW_VALUE' in col]

    if heatmap_on == 'Metadata_batch_id':
        average_df = filtered_df
        axis_labels = 'Metadata_batch_id'

    # Compute the cosine similarity
    raw_value_data = average_df[raw_value_columns]
    cosine_sim = cosine_similarity(raw_value_data)

    if absolute_cs:
        # Compute the absolute cosine similarity
        abs_cosine_sim = np.abs(cosine_sim)
    else:
        abs_cosine_sim = cosine_sim

    # Create a DataFrame for the absolute cosine similarity matrix
    abs_cosine_sim_df = pd.DataFrame(abs_cosine_sim, index=average_df[axis_labels], columns=average_df[axis_labels])

    # Plot the heatmap
    heatmap = sns.heatmap(abs_cosine_sim_df, annot=False, cmap='coolwarm', xticklabels=True, yticklabels=show_yticks, cbar=show_colorbar, ax=ax)
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # Make x-tick labels bold
    ax.set_xticklabels(ax.get_xticklabels(), fontweight='bold', fontsize=20)
    ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold', fontsize=20)
    
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    return average_df
        

def plot_multiple_heatmaps(dataframes, heatmap_on='target', show_colorbar=True, absolute_cs=True, fig_height=15, fig_width=15):
    if len(dataframes) == 1:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        average_df = plot_cosine_heatmap(ax, dataframes[0], heatmap_on, show_colorbar, absolute_cs)
    else:
        fig, axs = plt.subplots(1, len(dataframes), figsize=(fig_width, fig_height))
        for i, (ax, df) in enumerate(zip(axs, dataframes)):
            show_yticks = (i == 0)  # Show y-tick labels only for the first plot
            average_df = plot_cosine_heatmap(ax, df, heatmap_on, show_colorbar, absolute_cs, show_yticks)

    plt.tight_layout()
    os.makedirs('illustrations/figure_extended_data_01/', exist_ok=True)
    plt.savefig(f'illustrations/figure_extended_data_01/figure_extended_data_01_a_heatmaps_plots_cosine_similarity_abs_{absolute_cs}_on_{heatmap_on}.png', bbox_inches='tight', transparent=True, dpi=300)
    plt.show()
    
    return average_df

def plot_5_channels_HCI(channels):
    channel1, channel2, channel3, channel4, channel5 = io.imread(channels[0]),io.imread(channels[1]),io.imread(channels[2]),io.imread(channels[3]),io.imread(channels[4])
    # Normalize the channels to the range [0, 1]
    channel1 = channel1 / np.max(channel1)
    channel2 = channel2 / np.max(channel2)
    channel3 = channel3 / np.max(channel3)
    channel4 = channel4 / np.max(channel4)
    channel5 = channel5 / np.max(channel5)

    # Create an empty RGB image
    merged_image = np.zeros((channel1.shape[0], channel1.shape[1], 3), dtype=np.float32)

    # Assign colors to each channel
    merged_image[..., 0] = channel3  # Red
    merged_image[..., 1] = channel2  # Green
    merged_image[..., 2] = channel1  # Blue

    # Add far-red channel (Cy5) to the red channel
    merged_image[..., 0] += channel4

    # Add yellow/magenta channel to both red and green channels (to create yellow)
    merged_image[..., 0] += channel5
    merged_image[..., 1] += channel5

    # Clip the values to the range [0, 1]
    merged_image = np.clip(merged_image, 0, 1)

    return merged_image


def load_channels_from_paths(paths):
    """Convert list of 5 image paths -> (H, W, 5) numpy array"""
    return np.stack([imread(p) for p in paths], axis=-1)


def plot_images_for_compound(broad_0, broad_1, df_images):
    
    image_0 = df_images[df_images['broad_sample'] == broad_0].reset_index(drop=True)
    image_1 = df_images[df_images['broad_sample'] == broad_1].reset_index(drop=True)

    print('Target_0: ', image_0.target.unique())
    print('Compound_0: ', image_0.pert_iname.unique())
    print('Target_1: ', image_1.target.unique())
    print('Compound_1: ', image_1.pert_iname.unique())

    # --- safety check ---
    assert len(image_0) >= 3, "Not enough images for compound 0"
    assert len(image_1) >= 3, "Not enough images for compound 1"

    # --- get paths ---
    paths_image_0   = ast.literal_eval(image_0.iloc[0].image_path_list)
    paths_image_0_1 = ast.literal_eval(image_0.iloc[1].image_path_list)
    paths_image_0_2 = ast.literal_eval(image_0.iloc[2].image_path_list)

    paths_image_1   = ast.literal_eval(image_1.iloc[0].image_path_list)
    paths_image_1_1 = ast.literal_eval(image_1.iloc[1].image_path_list)
    paths_image_1_2 = ast.literal_eval(image_1.iloc[2].image_path_list)

    smile_0 = image_0.iloc[0].smiles
    smile_1 = image_1.iloc[0].smiles

    # --- LOAD + STACK CHANNELS (THIS FIXES YOUR ERROR) ---
    merged_image_0   = plot_5_channels_HCI(load_channels_from_paths(paths_image_0))
    merged_image_0_1 = plot_5_channels_HCI(load_channels_from_paths(paths_image_0_1))
    merged_image_0_2 = plot_5_channels_HCI(load_channels_from_paths(paths_image_0_2))

    merged_image_1   = plot_5_channels_HCI(load_channels_from_paths(paths_image_1))
    merged_image_1_1 = plot_5_channels_HCI(load_channels_from_paths(paths_image_1_1))
    merged_image_1_2 = plot_5_channels_HCI(load_channels_from_paths(paths_image_1_2))

    # --- FIGURE ---
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))

    # --- SMILES ---
    cmpd_cores_0 = Chem.MolFromSmiles(smile_0)
    img_smile_0 = Draw.MolToImage(cmpd_cores_0, bgColor=(255, 255, 255, 0))

    cmpd_cores_1 = Chem.MolFromSmiles(smile_1)
    img_smile_1 = Draw.MolToImage(cmpd_cores_1, bgColor=(255, 255, 255, 0))

    axes[0, 0].imshow(img_smile_0); axes[0, 0].axis('off')
    axes[0, 1].imshow(img_smile_1); axes[0, 1].axis('off')

    # --- HCI images ---
    axes[1, 0].imshow(merged_image_0);   axes[1, 0].axis('off')
    axes[1, 1].imshow(merged_image_1);   axes[1, 1].axis('off')

    axes[2, 0].imshow(merged_image_0_1); axes[2, 0].axis('off')
    axes[2, 1].imshow(merged_image_1_1); axes[2, 1].axis('off')

    axes[3, 0].imshow(merged_image_0_2); axes[3, 0].axis('off')
    axes[3, 1].imshow(merged_image_1_2); axes[3, 1].axis('off')

    # --- layout ---
    plt.subplots_adjust(wspace=-0.795, hspace=0.4)
    plt.tight_layout(pad=0.5)

    os.makedirs('illustrations/figure_extended_data_01/', exist_ok=True)
    plt.savefig(
        f'illustrations/figure_extended_data_01/figure_extended_data_01_b_compound_hci_{broad_0+broad_1}.png',
        bbox_inches='tight',
        pad_inches=0,
        transparent=True
    )

    plt.show()
    
################################################################################
# Figure extended data 02.                                                     #
################################################################################

def plot_with_without_post_proc_dinov2_ablation(df_path='merged_ablation_post_processing_results.csv', xx='mAP_pnsb', yy='mAP_nscb', show_legends=True,figsize=(9, 7)):

    # Load the data
    df = pd.read_csv(df_path)
    df.replace("Cell Profiler", "CellProfiler", inplace=True)
#     df.replace("DINOv2 ViT-B16 (multi-batch)", "DINOv2 ViT-B16 (cross-batch no aug)", inplace=True)
#     df.replace("DINOv2 ViT-B16 (multi-batch + aug)", "DINOv2 ViT-B16 (cross-batch)", inplace=True)

    # Create a new column for the combination of sphering, mad_wholePlate, and harmony
    df['combination'] = df.apply(lambda row: f"{row['sphering']}_{row['mad_wholePlate']}_{row['harmony']}", axis=1)

    # Select only numeric columns for aggregation
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    group_cols = ['method', 'combination']
    mean_df = df[group_cols + numeric_cols].groupby(group_cols).mean().reset_index()

    # Function to get the max rows per method where at least one combination is True
    def get_max_rows_with_post_processing(df, group_col, value_col):
        # Filter rows where at least one post-processing step is True
        df_with_post_processing = df[df['combination'].str.contains('True')]
        return df_with_post_processing.loc[df_with_post_processing.groupby(group_col)[value_col].idxmax()]

    # Keep only the rows with the maximum values per method where at least one combination is True
    max_rows_with_post_processing = get_max_rows_with_post_processing(mean_df, 'method', 'mAP_nscb')

    # Filter the rows where all post-processing steps are False
    no_post_processing_rows = mean_df[mean_df['combination'] == 'False_False_False']

    # Combine the filtered rows
    filtered_df = pd.concat([max_rows_with_post_processing, no_post_processing_rows]).drop_duplicates().reset_index(drop=True)

    # Create a new column indicating "With post processing" or "Without post processing"
    def post_processing_label(combination):
        sphering, mad_wholePlate, harmony = combination.split('_')
        if sphering == 'True' or mad_wholePlate == 'True' or harmony == 'True':
            return 'With Post-processing'
        else:
            return 'Without Post-processing'

    filtered_df['post_processing'] = filtered_df['combination'].apply(post_processing_label)

    # Define custom color palette for the combinations
    palette = {
        'With Post-processing': '#98df8a',  # Green
        'Without Post-processing': '#ff9896'  # Red
    }

    # Define custom marker dictionary for the methods
    markers = {
        'CellProfiler': '^',
        'DINOv2 ViT-B16 (cross-batch no aug)': 'p',
        'DINOv2 ViT-B16 (cross-batch)': 'X',
        'DINOv2 ViT-B16 (short sequence)': 'o',
        'DINOv2 ViT-B16 (one-source)': '*',
        'DINOv2 ViT-B8 (multi-source)': 's',
        'DINOv2 ViT-B16 (multi-source)': 'D',
        'DINOv2 ViT-S16 (multi-source)': 'H',
    }

    # Set the style and context for the plot
    sns.set(style="whitegrid", context="talk")

    # Create the plot
    plt.figure(figsize=figsize)  # Increased figure size for more space 9,7
    scatter = sns.scatterplot(data=filtered_df, x=xx, y=yy, hue='post_processing', style='method', palette=palette, markers=markers, s=400, edgecolor='w', linewidth=0.5, legend=show_legends)
    
    # After creating the plot and before saving/showing, add:
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)

    if show_legends:
        # Customize the legend
        handles, labels = scatter.get_legend_handles_labels()
        method_labels = [label for label in labels if label in markers.keys()]
        combination_labels = [label for label in labels if label not in markers.keys()]
        method_handles = [handle for handle, label in zip(handles, labels) if label in markers.keys()]
        combination_handles = [handle for handle, label in zip(handles, labels) if label not in markers.keys()]

        # Add legend for methods in the upper left corner
        method_legend = plt.legend(method_handles, method_labels, fontsize='5', loc='lower right', frameon=False, title=None, prop={'weight': 'bold'})
        plt.gca().add_artist(method_legend)

        # Remove the "post_processing" and "methods" entries from the combination labels and handles if they exist
        unwanted_labels = ['post_processing', 'method']
        for unwanted in unwanted_labels:
            while unwanted in combination_labels:
                index = combination_labels.index(unwanted)
                combination_labels.pop(index)
                combination_handles.pop(index)

        # Define new markers for the second legend
        second_legend_markers = {
            'With Post-processing': 's',  # Circle
            'Without Post-processing': 's'  # Square
        }

        # Create custom legend handles for the second legend
        second_legend_handles = [Line2D([0], [0], marker=second_legend_markers[label], color='w', label=label, 
                                        markerfacecolor=palette[label], markersize=20) for label in combination_labels]

        # Add legend for post processing in the lower right corner
        post_processing_legend = plt.legend(second_legend_handles, combination_labels, fontsize='20', loc='upper left', frameon=False, title=None, prop={'weight': 'bold'})
        plt.gca().add_artist(post_processing_legend)

    # Titles and labels
    if xx == 'mAP_pnsb':
        plt.xlabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=24, weight='bold')
    elif xx == 'mAP_nscb':
        plt.xlabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=24, weight='bold')
    else:
        plt.xlabel(xx, fontsize=24, weight='bold')

    if yy == 'mAP_nscb':
        plt.ylabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=24, weight='bold')
    elif yy == 'accuracy':
        plt.ylabel('Accuracy', fontsize=24, weight='bold')
    else:
        plt.ylabel(yy, fontsize=24, weight='bold')
        

    # Adjust the grid and background
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.gca().set_facecolor('white')

    plt.grid(False)
    
    # Show the plot
    plt.tight_layout()
    
    
    os.makedirs('illustrations/figure_extended_data_02/', exist_ok=True)
    plt.savefig(f"illustrations/figure_extended_data_02/figure_extended_data_02_a_xx_{xx}_yy_{yy}.png", dpi=400, transparent=True)
    plt.show()
    
################################################################################
# Figure extended data 03.                                                     #
################################################################################

def get_tensor_5ch(I,transform1,patch_size=16):
    '''
        It takes an image of (N, W,H) where N is the number of channels (N<5)
        it returns a tensor of 5-ch image and it zero-padds any missing channels (5,W,H)
    '''
    dim = I.shape
    n_pad_channels = int(5 - dim[0])
    if dim[0]<5:
        img_5ch = np.pad(I, ((0,n_pad_channels), (0, 0), (0, 0)), mode='constant')
    else:
        img_5ch = I
    img = transform1(np.stack(img_5ch,axis=-1)); 
    w, h = img.shape[1] - img.shape[1] % patch_size, img.shape[2] - img.shape[2] % patch_size
    img = img[:, :w, :h].unsqueeze(0)
    w_featmap = img.shape[-2] // patch_size
    h_featmap = img.shape[-1] // patch_size
    # print('The tensor dim = ', img.shape)
    return img,w_featmap,h_featmap

class hci_TestDATAaugemnt(object):
    def __init__(self):
        self.transform_1 = transforms.ToTensor()
    def __call__(self, sample):
        # HCI_transformed = torch.tensor(())
        HCI_transformed = self.transform_1(sample)
        return HCI_transformed
    
transform1 = hci_TestDATAaugemnt()

def get_spatial_pca_vit(model, img, use_otsu=False,patch_s=16,show=True):
    '''
        This function computes spatially-mapped pca of vit-batches
        fg_thr: threshold  to mask foreground in pca_level1
        use_otsu: if true it will overwrite fg_thr with a new value
        returns pca_level1 and pca_level2
        pca_level1: helps to distinguish background/foreground
        pca_level2: helps highlights structural variations in the foreground objects
    '''
    #---STEP.1: convert image into tensor
    patch_s = patch_s
    hci_ch1 = np.squeeze(img[0,:,:])
    img_tensor,w_featmap,h_featmap = get_tensor_5ch(img,transform1,patch_size=patch_s)
    img_tensor = img_tensor.to('cuda') 
    with torch.no_grad():
        features_dict = model.forward_features(img_tensor)
        
    #---STEP.2:get normalized token batches
    patch_tokens = features_dict['x_norm_patchtokens'].cpu().detach().numpy().squeeze()
    
    pca_level1 = PCA(n_components=1)
    reduced_patches = pca_level1.fit_transform(patch_tokens)
    norm_patches = reduced_patches
    
    img_patches_1 = norm_patches.reshape(w_featmap, h_featmap)
    
    #----STEP.3.2: Set a threshold to mask foreground
    img_patches_2 = img_patches_1.copy()
    if use_otsu:
        fg_thr = threshold_otsu(img_patches_2) #Otsu Threshold
    else:
        fg_thr=0

    #---STEP3.3. use hci_ch1 to identify foreground
    zoom_factor = w_featmap/hci_ch1.shape[0]
    hci_ch1_s = zoom(hci_ch1, zoom_factor)
    img_2_vec = hci_ch1_s.flatten()
    mask_1 = img_patches_2>=fg_thr
    mask_2 = img_patches_2<fg_thr
    corr1 = np.corrcoef(img_2_vec, mask_1.flatten())[0,1]
    corr2 = np.corrcoef(img_2_vec, mask_2.flatten())[0,1]
    if corr1>corr2:
        mask = mask_1
    else:
        mask = mask_2
    #---Foreground mask:
    img_patches_2[np.logical_not(mask)] = 0
    
    pca_level2 = PCA(n_components=3)
    
    # extract foreground patches
    fg_patches = patch_tokens[mask.ravel(),:]
    reduced_fg_patches = pca_level2.fit_transform(fg_patches)
    reduced_fg_patches = scale_features_to_range(reduced_fg_patches)

    #---STEP.5: Visualize RGB image
    patch_image = np.zeros((w_featmap*h_featmap,3), dtype='float32')
    patch_image[mask.ravel(),:] = reduced_fg_patches
    color_patches = patch_image.reshape(w_featmap, h_featmap,3)
    
    if show:
        #---Visualize images
        plt.figure(figsize=(8,8))
        # Adjust spacing between plots
        plt.subplots_adjust(wspace=0.02, hspace=0)
        plt.tight_layout()
        #---PLOT.1
        plt.subplot(1, 2, 1)  
        plt.imshow(plot_5_channels_HCI(img.permute(1, 2, 0).cpu().numpy()))
        # plt.title('Original HCI',fontsize=12)
        plt.axis('off')
        #---PLOT.2
        plt.subplot(1, 2, 2)  
        plt.imshow(color_patches)
        # plt.title('spatially-mapped pca (dinov2 features)',fontsize=12)
        plt.axis('off')
    
    
    return img_patches_1,img_patches_2, color_patches


def scale_features_to_range(arr, feature_range=(0, 1)):
    """
    Scales the features of the input array to the specified range (default is (0, 1)).
    Parameters:
    arr (numpy.ndarray): Input array to be scaled.
    feature_range (tuple): Desired range of transformed data.
    Returns:
    numpy.ndarray: Scaled array with features in the specified range.
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    scaled_arr = scaler.fit_transform(arr)
    return scaled_arr

def plot_5_channels_HCI(channels):
    # Normalize the channels to the range [0, 1]
    channel1 = channels[:, :, 0] / np.max(channels[:, :, 0])
    channel2 = channels[:, :, 1] / np.max(channels[:, :, 1])
    channel3 = channels[:, :, 2] / np.max(channels[:, :, 2])
    channel4 = channels[:, :, 3] / np.max(channels[:, :, 3])
    channel5 = channels[:, :, 4] / np.max(channels[:, :, 4])

    # Create an empty RGB image
    merged_image = np.zeros((channel1.shape[0], channel1.shape[1], 3), dtype=np.float32)

    # Assign colors to each channel
    merged_image[..., 0] = channel3  # Red
    merged_image[..., 1] = channel2  # Green
    merged_image[..., 2] = channel1  # Blue

    # Add far-red channel (Cy5) to the red channel
    merged_image[..., 0] += channel4

    # Add yellow/magenta channel to both red and green channels (to create yellow)
    merged_image[..., 0] += channel5
    merged_image[..., 1] += channel5

    # Clip the values to the range [0, 1]
    merged_image = np.clip(merged_image, 0, 1)

    return merged_image

def plot_nucleus_area_comparison(pickle_file):
    # Load data from pickle
    with open(pickle_file, 'rb') as f:
        data = pickle.load(f)
    
    # Extract data for each set
    original_nucleus_area_1 = data['original_nucleus_area_1']
    pca_nucleus_area_1 = data['pca_nucleus_area_1']
    correlation_matrix_1 = data['correlation_matrix_1']
    
    original_nucleus_area_2 = data['original_nucleus_area_2']
    pca_nucleus_area_2 = data['pca_nucleus_area_2']
    correlation_matrix_2 = data['correlation_matrix_2']
    
    original_nucleus_area_3 = data['original_nucleus_area_3']
    pca_nucleus_area_3 = data['pca_nucleus_area_3']
    correlation_matrix_3 = data['correlation_matrix_3']
    
    # Set font and plot limits
    plt.rcParams.update({'font.size': 14})
    x_limits = [0, 300]
    y_limits = [0, 300]
    ticks = range(0, 301, 50)
    
    # Create figure
    plt.figure(figsize=(18, 3.5))
    
    # Helper to plot each subplot
    def plot_subplot(ax, orig, pca, corr, title):
        ax.scatter(orig, pca, color='purple', s=3)
        ax.plot(x_limits, x_limits, color='black', linestyle='--', linewidth=1)
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel('Original Nucleus Rel. Area', fontsize=16, fontweight='bold')
        ax.set_ylabel('PCA Nucleus Rel. Area', fontsize=16, fontweight='bold')
        ax.text(x_limits[0] + 20, y_limits[1], f'Corr Coeff: {corr[0, 1]:.2f}', fontsize=14, color='gray', fontweight='bold', verticalalignment='top')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_title(title, fontsize=14)
    
    # Plot each set
    ax1 = plt.subplot(1, 3, 1)
    plot_subplot(ax1, original_nucleus_area_1, pca_nucleus_area_1, correlation_matrix_1, 'SB-203580')
    
    ax2 = plt.subplot(1, 3, 2)
    plot_subplot(ax2, original_nucleus_area_2, pca_nucleus_area_2, correlation_matrix_2, 'NVS-PAK-1')
    
    ax3 = plt.subplot(1, 3, 3)
    plot_subplot(ax3, original_nucleus_area_3, pca_nucleus_area_3, correlation_matrix_3, 'NVP-AEW541')
    
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3)
    plt.show()

    
################################################################################
# Figure extended data 04.                                                     #
################################################################################


def agg_data(df_d: pd.DataFrame, agg_cols=['well', 'field'], agg_type=['median']):
    '''
    Perform specified aggregations on the ssl features which are grouped based on agg_cols
    agg_type: can be more than one item e.g. ['mean', 'std'] then the summation of them will be computed.
    '''
    feat_names = get_feature_columns(df_d)
    meta_names = get_meta_columns(df_d)
    meta_other = [col for col in meta_names if col not in agg_cols]

    # Speed-up: aggregate all feature columns in one vectorised call per agg type
    # instead of a per-column aggregation dictionary.
    grouped = df_d.groupby(agg_cols)

    feat_agg = None
    for agg_t in agg_type:
        df_temp = grouped[feat_names].agg(agg_t)
        # Sum the aggregated results when several agg types are given
        feat_agg = df_temp if feat_agg is None else feat_agg + df_temp

    meta_agg = grouped[meta_other].first()

    df_agg = pd.concat([feat_agg, meta_agg], axis=1).reset_index()
    # Same column order as the former dict-based aggregation: features, then metadata
    return df_agg[feat_names + meta_names]

"""Transform observation variables by specified groups.
References
----------
.. [1] Kessy et al. 2016 "Optimal Whitening and Decorrelation" arXiv: https://arxiv.org/abs/1512.00809
Code Reference: https://github.com/cytomining/pycytominer/blob/442219e8f0837208a4b8f8e1fefa7b688cb90a74/pycytominer/operations/transform.py#L143-L190
"""

class Spherize(BaseEstimator, TransformerMixin):
    """Class to apply a sphering transform (aka whitening) data in the base sklearn
    transform API. Note, this implementation is modified/inspired from the following
    sources:
    1) A custom function written by Juan C. Caicedo
    2) A custom ZCA function at https://github.com/mwv/zca
    3) Notes from Niranj Chandrasekaran (https://github.com/cytomining/pycytominer/issues/90)
    4) The R package "whitening" written by Strimmer et al (http://strimmerlab.org/software/whitening/)
    5) Kessy et al. 2016 "Optimal Whitening and Decorrelation" [1]_
    Attributes
    ----------
    epsilon : float
        fudge factor parameter
    center : bool
        option to center the input X matrix
    method : str
        a string indicating which class of sphering to perform
    """

    def __init__(self, epsilon=1e-6, center=True, method="ZCA"):
        """
        Parameters
        ----------
        epsilon : float, default 1e-6
            fudge factor parameter
        center : bool, default True
            option to center the input X matrix
        method : str, default "ZCA"
            a string indicating which class of sphering to perform
        """
        avail_methods = ["PCA", "ZCA", "PCA-cor", "ZCA-cor"]

        self.epsilon = epsilon
        self.center = center

        assert (
            method in avail_methods
        ), f"Error {method} not supported. Select one of {avail_methods}"
        self.method = method

    def fit(self, X, y=None):
        """Identify the sphering transform given self.X
        Parameters
        ----------
        X : pandas.core.frame.DataFrame
            dataframe to fit sphering transform
        Returns
        -------
        self
            With computed weights attribute
        """
        # Get the mean of the features (columns) and center if specified
        self.mu = X.mean()
        if self.center:
            X = X - self.mu

        # Get the covariance matrix
        C = (1 / X.shape[0]) * np.dot(X.transpose(), X)

        if self.method in ["PCA", "ZCA"]:
            # Get the eigenvalues and eigenvectors of the covariance matrix
            s, U = eigh(C)

            # Fix sign ambiguity of eigenvectors
            U = pd.DataFrame(U * np.sign(np.diag(U)))

            # Process the eigenvalues into a diagonal matrix and fix rounding errors
            D = np.diag(1.0 / np.sqrt(s.clip(self.epsilon)))

            # Calculate the sphering matrix
            self.W = np.dot(D, U.transpose())

            # If ZCA, perform additional rotation
            if self.method == "ZCA":
                self.W = np.dot(U, self.W)

        if self.method in ["PCA-cor", "ZCA-cor"]:
            # Get the correlation matrix
            R = np.corrcoef(X.transpose())

            # Get the eigenvalues and eigenvectors of the correlation matrix
            try:
                t, G = eigh(R)
            except ValueError:
                raise ValueError(
                    "Divide by zero error, make sure low variance columns are removed"
                )

            # Fix sign ambiguity of eigenvectors
            G = pd.DataFrame(G * np.sign(np.diag(G)))

            # Process the eigenvalues into a diagonal matrix and fix rounding errors
            D = np.diag(1.0 / np.sqrt(t.clip(self.epsilon)))

            # process the covariance diagonal matrix and fix rounding errors
            v = np.diag(1.0 / np.sqrt(np.diag(C).clip(self.epsilon)))

            # Calculate the sphering matrix
            self.W = np.dot(np.dot(D, G.transpose()), v)

            # If ZCA-cor, perform additional rotation
            if self.method == "ZCA-cor":
                self.W = np.dot(G, self.W)

        return self

    def transform(self, X, y=None):
        """Perform the sphering transform
        Parameters
        ----------
        X : pd.core.frame.DataFrame
            Profile dataframe to be transformed using the precompiled weights
        y : None
            Has no effect; only used for consistency in sklearn transform API
        Returns
        -------
        pandas.core.frame.DataFrame
            Spherized dataframe
        """
        return np.dot(X - self.mu, self.W.transpose())


class RobustMAD(BaseEstimator, TransformerMixin):
    """Class to perform a "Robust" normalization with respect to median and mad
        scaled = (x - median) / mad
    Attributes
    ----------
    epsilon : float
        fudge factor parameter
    """

    def __init__(self, epsilon=1e-18):
        self.epsilon = epsilon

    def fit(self, X, y=None):
        """Compute the median and mad to be used for later scaling.
        Parameters
        ----------
        X : pandas.core.frame.DataFrame
            dataframe to fit RobustMAD transform
        Returns
        -------
        self
            With computed median and mad attributes
        """
        # Get the mean of the features (columns) and center if specified
        self.median = X.median()
        self.mad = pd.Series(
            median_abs_deviation(X, nan_policy="omit"), index=self.median.index
        )
        return self

    def transform(self, X, copy=None):
        """Apply the RobustMAD calculation
        Parameters
        ----------
        X : pandas.core.frame.DataFrame
            dataframe to fit RobustMAD transform
        Returns
        -------
        pandas.core.frame.DataFrame
            RobustMAD transformed dataframe
        """
        return (X - self.median) / (self.mad + self.epsilon)  
    
def Visualize_tSNE_bbbc021(df_tSNE, meta_1='', meta_2='', figsize=(7, 7), legend_1=True, legend_2=True, s=5, style=False, save_pth=''):
    """
    This function provides two scatter plots based on tSNE data.
    It colors the plots according to the specified metadata columns.
    
    Parameters:
    - df_tSNE: DataFrame containing tSNE coordinates and metadata.
    - meta_1, meta_2: Column names to color the tSNE map accordingly.
    - figsize: Size of the figure.
    - legend_1, legend_2: Boolean flags to display legends.
    - s: Size of the markers.
    - style: If True, use different marker styles for the second plot.
    - save_pth: Path to save the plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # First plot
    if meta_1:
        palette_1 = sns.color_palette("deep", n_colors=len(df_tSNE[meta_1].unique()))
        hue_order = sorted(np.unique((df_tSNE[meta_1])), key=float)
        sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_1, legend='full' if legend_1 else False, palette=palette_1, s=s, hue_order=hue_order, ax=axes[0])
        # axes[0].set_title('Colored by ' + meta_1)
        if legend_1:
            legend = axes[0].legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
            legend.get_frame().set_visible(False)  # Hide the legend frame
            legend.get_frame().set_facecolor('none')  # Make the legend background transparent
            for text in legend.get_texts():
                text.set_fontweight('bold')
        axes[0].axis('off')
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
        axes[0].spines['bottom'].set_visible(False)
        axes[0].spines['left'].set_visible(False)

    # Second plot
    if meta_2:
        palette_2 = sns.color_palette("deep", n_colors=len(df_tSNE[meta_2].unique()))
        if style:
            sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, style=meta_2, legend='full' if legend_2 else False, palette=palette_2, s=s, ax=axes[1])
        else:
            sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend='full' if legend_2 else False, palette=palette_2, s=s, ax=axes[1])
        # axes[1].set_title('Colored by ' + meta_2)
        if legend_2:
            legend = axes[1].legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
            legend.get_frame().set_visible(False)  # Hide the legend frame
            legend.get_frame().set_facecolor('none')  # Make the legend background transparent
            for text in legend.get_texts():
                text.set_fontweight('bold')
        axes[1].axis('off')
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        axes[1].spines['bottom'].set_visible(False)
        axes[1].spines['left'].set_visible(False)

    # Save the plot if a path is provided
    if save_pth:
        plt.savefig(save_pth, format='png', bbox_inches='tight', dpi=300, transparent=True)

    # Optionally show the plot (if needed)
    plt.show()
    
def Apply_gSpherize (df_d:pd.DataFrame(), check_col='moa', control_key='DMSO', method='ZCA-cor', REG_PARAM=1e-06,center=True):
    '''
        df_control and df_data went through MAD Normalization first
        method: ["PCA", "ZCA", "PCA-cor", "ZCA-cor"]
    '''
    df_d_tvn = pd.DataFrame()
    
    #--Feature Names
    feature_columns = get_feature_columns(df_d)
    meta_cols = get_meta_columns(df_d) 
    
    #---Get Features
    df_dmso = df_d[df_d[check_col]==control_key].reset_index(drop=True)
    dmso_np = df_dmso[feature_columns].to_numpy()
    SSL_np = df_d[feature_columns].to_numpy()
    #---Apply ZCA-TVN
    sph_scaler = Spherize(method=method,epsilon=REG_PARAM,center=center)
    sph_fited = sph_scaler.fit(dmso_np) #Get Sphere transformer based on control data
    SSL_corrected = sph_fited.transform(SSL_np)
    #---Return Dataframe
    df_d_tvn = pd.DataFrame(SSL_corrected, columns=feature_columns)
    #---Populate more meta data (one concat instead of repeated inserts; same column order)
    return _prepend_meta_columns(df_d_tvn, df_d, meta_cols)


def _prepend_meta_columns(df_features, df_source, meta_cols):
    '''
        Prepends df_source[meta_cols] to df_features in reversed order, which is the
        column order the former loop of df.insert(0, ...) calls produced.
    '''
    meta_df = pd.DataFrame({col: df_source[col].values for col in reversed(meta_cols)},
                           index=df_features.index)
    return pd.concat([meta_df, df_features], axis=1)

def plot_confusion_matrix(y_true, y_pred, classes, cmap=plt.cm.Blues, save_path='cm.svg', show_tick_labels=True):
    """
    Plots the confusion matrix and annotates overall classification accuracy for each class,
    with each class colored relative to its own performance but displaying absolute numbers.
    """
    
    # Compute the confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    # Normalize the confusion matrix by row (i.e., by the number of true instances per class)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Set up the matplotlib figure
    plt.figure(figsize=(3.5, 4.5))  # Adjusted for typical column width in two-column A4 paper
    ax = sns.heatmap(cm_normalized, annot=cm, fmt="d", cmap=cmap, xticklabels=classes, yticklabels=classes, cbar=False, annot_kws={"size": 14})
    
    if show_tick_labels:
        # Improve the visibility of labels and title
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=16, fontweight='bold')
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=16, fontweight='bold')
    else:
        # Remove tick labels
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    
    # Adjust layout to make room for class accuracy annotations
    plt.subplots_adjust(right=0.9 + 0.05 * len(classes))
    
    # Save the plot if a save_path is provided
    if save_path:
        plt.savefig(save_path, format='svg', dpi=300, bbox_inches='tight',transparent=True)
    
    # Show the plot
    plt.show()
    
def Compute_NSC_KNN(df, label_col='moa', k=1, nscb=False, agg_cols = ['treatment'], agg_type=['median'], metric='cosine', 
                    get_conf_matrix=False, show_wrong_preds=False, save_conf_matrix='',show_tick_labels=True):
    """
    Evaluate the Not-Same-Compound (NSC) and optionally Not-Same-Compound-and-Batch (NSCB) using KNN.
    """
    # Aggregate data
    df_agg = agg_data(df, agg_cols=agg_cols, agg_type=agg_type)
    df_agg = df_agg.groupby("moa").filter(lambda x: x['compound'].nunique() >= 2)

    if nscb:
        df_agg = df_agg.groupby("moa").filter(lambda x: x['Batch'].nunique() >= 2)
    
    feature_columns = get_feature_columns(df_agg)
    classes = df_agg[label_col].unique()

    score_value, y_true, y_pred = [], [], []
    correct, total = 0, 0

    # Speed-up: compute all pairwise distances once instead of fitting a new
    # KNeighborsClassifier for every row (same leave-one-compound-out logic).
    features = df_agg[feature_columns].to_numpy(dtype=np.float64)
    labels = df_agg[label_col].to_numpy()
    compounds = df_agg['compound'].to_numpy()
    batches = df_agg['Batch'].to_numpy()
    dist = pairwise_distances(features, metric=metric)

    for i in range(len(df_agg)):
        batch_id, cmpd_name, ref_moa = batches[i], compounds[i], labels[i]

        remaining = compounds != cmpd_name
        if nscb:
            remaining &= batches != batch_id

        if not np.any(labels[remaining] == ref_moa):
            continue

        remaining_idx = np.flatnonzero(remaining)
        n_neighbors = min(k, len(remaining_idx))
        nn_idx = remaining_idx[np.argsort(dist[i, remaining_idx], kind='stable')[:n_neighbors]]
        # Majority vote; ties go to the smallest label (same as KNeighborsClassifier)
        nn_labels, nn_counts = np.unique(labels[nn_idx], return_counts=True)
        pred_moa = nn_labels[np.argmax(nn_counts)]

        y_true.append(ref_moa)
        y_pred.append(pred_moa)
        
        if ref_moa == pred_moa:
            correct += 1
            score_value.append(1)
        else:
            score_value.append(0)
            if show_wrong_preds:
                print(f'Wrong prediction for compound {cmpd_name} with moa {ref_moa} in Batch {batch_id} ---> predicted as moa {pred_moa}')
        total += 1

    accuracy = correct / total if total > 0 else 0
    print(f"{('NSCB' if nscb else 'NSC')} Accuracy: {correct} correct out of {total} = {accuracy}")

    if get_conf_matrix:
        plot_confusion_matrix(y_true, y_pred, classes, save_path=save_conf_matrix,show_tick_labels=show_tick_labels)
        
def get_tSNE_SSL_bbbc021(df_d:pd.DataFrame(), meta_key='RAW_VALUE', perpltxy=30, nan_axis=0):
    '''
        takes a dataframe in which the feature columns should have "RAW_VALUE"
        returns dataframe with meta_data and t-SNE features 
    '''
    feature_names = get_feature_columns(df_d, key_v=meta_key) 
    if nan_axis==0: 
        df_d.dropna(subset=feature_names, axis=nan_axis, inplace=True) #"rows (axis=0)
        SSL_Features = df_d[feature_names]
    else:
        SSL_Features = df_d[feature_names]
        SSL_Features.dropna(axis=1, inplace=True) #"columns (axis=1)
    
     
    fit = TSNE(n_components=2,random_state=0, perplexity=perpltxy, n_jobs=-1)
    tsne_map = fit.fit_transform(SSL_Features)
    tSNE_fram = {"tSNE1":tsne_map[:,0], "tSNE2":tsne_map[:,1]}
    df_tSNE= pd.DataFrame(tSNE_fram)
    #---build dataframe
    meta_header = [col for col in df_d.columns if meta_key not in col]
    return _prepend_meta_columns(df_tSNE, df_d, meta_header)

###############################################################################################################################################################################################################################################################################################################################################################################################################
# SUPLEMENTAR FIGURES
###############################################################################################################################################################################################################################################################################################################################################################################################################
     
################################################################################
# Figure S01.                                                                  #
################################################################################       
        
def plot_method_vs_combination_jumpcp(df_path='merged_ablation_post_processing_results.csv', xx='mAP_pnsb', yy='mAP_nscb', show_methods_legend=True, show_combinations_legend=True):
    
    # Load the data
    df = pd.read_csv(df_path)

    # Create a new column for the combination of sphering, mad_wholePlate, and harmony
    df['combination'] = df.apply(lambda row: f"{row['sphering']}_{row['mad_wholePlate']}_{row['harmony']}", axis=1)

    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    # Include the columns needed for grouping
    numeric_cols.extend(['method', 'combination'])
    
    # Compute the mean values for each combination of method and combination across all sources
    mean_df = df[numeric_cols].groupby(['method', 'combination']).mean().reset_index()

    palette = {
        'True_False_True': '#aec7e8',  # Pastel Blue
        'False_False_True': '#ffbb78',  # Pastel Orange
        'False_False_False': '#ff9896',  # Pastel Red
        'True_True_True': '#98df8a',  # Pastel Green
        'False_True_True': '#c5b0d5',  # Pastel Purple
        'False_True_False': '#c49c94',  # Pastel Brown
        'True_False_False': '#f7b6d2',  # Pastel Pink
        'True_True_False': '#c7c7c7'   # Pastel Gray
    }
    
    # Define custom marker dictionary for the methods
    markers = {
        'iTPN HiViT-B16': 'o',
        'MAE ViT-B16': '*',
        'DINO ViT-B16': 's',
        'DINOv2 ViT-B16': 'D',
        'Cell Profiler': '^',
    }

    # Set the style and context for the plot
    sns.set(style="whitegrid", context="talk")

    # Create the plot
    plt.figure(figsize=(14, 7))
    scatter = sns.scatterplot(data=mean_df, x=xx, y=yy, hue='combination', style='method', palette=palette, markers=markers, s=150, edgecolor='w', linewidth=0.5)

    # Customize the legend
    handles, labels = scatter.get_legend_handles_labels()
    method_labels = [label for label in labels if label in markers.keys()]
    combination_labels = [label for label in labels if label not in markers.keys()]
    method_handles = [handle for handle, label in zip(handles, labels) if label in markers.keys()]
    combination_handles = [handle for handle, label in zip(handles, labels) if label not in markers.keys()]

    # Filter out any combination labels that do not match the expected format
    valid_combination_labels = ['False_False_False',
                                'True_False_False',
                                'False_True_False',
                                'False_False_True',
                                'True_True_False',
                                'True_False_True',
                                'False_True_True',
                                'True_True_True']

    # Add legends for methods and combinations based on the flags
    if show_methods_legend:
        plt.legend(method_handles, method_labels, title="Methods", title_fontsize='13', fontsize='11', loc='best', frameon=True)
    elif show_combinations_legend:
        plt.legend(combination_handles, combination_labels, title="Combinations", title_fontsize='13', fontsize='11', loc='best', frameon=True)
    else:
        plt.legend().set_visible(False)

    # Create a table for the combinations
    combination_table_data = {
        'Sphering': [label.split('_')[0] for label in valid_combination_labels],
        'MAD': [label.split('_')[1] for label in valid_combination_labels],
        'Harmony': [label.split('_')[2] for label in valid_combination_labels],
        'Color': [''] * len(valid_combination_labels)  # Placeholder for the color cells
    }

    # Replace True/False with check symbol and "-"
    combination_table_df = pd.DataFrame(combination_table_data).replace({'True': '✓', 'False': '-'})

    # Add the table to the plot
    table = plt.table(cellText=combination_table_df.values,
                      colLabels=combination_table_df.columns,
                      cellLoc='center',
                      loc='right',
                      bbox=[1.05, 0.1, 0.4, 0.8],  # Adjust the bbox to position the table
                      colColours=['#f0f0f0']*4,  # Light grey background for column headers
                      colWidths=[0.3, 0.3, 0.3, 0.3])  # Add more space between columns

    # Apply colors to the table cells
    for i, label in enumerate(valid_combination_labels):
        color = palette.get(label, '#ffffff')  # Default to white if the label is not in the palette
        table[(i+1, 3)].set_facecolor(color)  # Fill the 'Color' cell with the respective color

    # Increase font size in the table and adjust symbol size
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Make column titles bold
    for key, cell in table.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(weight='bold')
        if key[0] > 0 and key[1] < 3:  # Increase size of check and dash symbols
            cell.set_text_props(fontsize=14)

    # Add padding to the cells
    for key, cell in table.get_celld().items():
        cell.PAD = 0.2  # Adjust padding

    # Titles and labels
    # plt.title('Ablation Post Processing Methods (Averaged by Source)', fontsize=16, weight='bold')
    
    if xx == 'mAP_nscb':
        plt.xlabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=18, weight='bold')
    elif xx == 'mAP_pnsb':
        plt.xlabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=18, weight='bold')
    else:
        plt.xlabel(xx, fontsize=18, weight='bold')

    if yy == 'mAP_nscb':
        plt.ylabel('mean mAP Phenotypic Consistency (NSCB)', fontsize=18, weight='bold')
    elif yy == 'accuracy':
        plt.ylabel('Accuracy', fontsize=18, weight='bold')
    else:
        plt.ylabel(yy, fontsize=18, weight='bold')

    # Adjust the grid and background
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.gca().set_facecolor('white')

    # Show the plot
    plt.tight_layout()
    plt.grid(False)
    os.makedirs("illustrations/figure_S01/", exist_ok=True)
    plt.savefig(f"illustrations/figure_S01/sup_ablation_postp_xx_{xx}_yy_{yy}.png", dpi=400, transparent=True)
    plt.show()
    
def plot_cell_prof_vs_ssl_jumpcp(df_path='merged_ablation_post_processing_results.csv', xx='mAP_pnsb', yy='mAP_nscb'):

    # Load the data
    df = pd.read_csv(df_path)

    # Check if 'method' column exists
    if 'method' not in df.columns:
        raise ValueError("The 'method' column is not present in the DataFrame.")
    
    # List of methods to iterate over, excluding 'Cell Profiler'
    methods = df['method'].unique()
    methods = methods[methods != 'Cell Profiler']
    methods = ['MAE ViT-B16',
               'iTPN HiViT-B16',
               'DINO ViT-B16',
               'DINOv2 ViT-B16']
    
    # Create a new column for the combination of sphering, mad_wholePlate, and harmony
    df['combination'] = df.apply(lambda row: f"{row['sphering']}_{row['mad_wholePlate']}_{row['harmony']}", axis=1)
    
    # Group by 'source' and 'method' and get the row with the maximum 'mAP_pnsb' for each group
    df = df.loc[df.groupby(['source', 'method'])[xx].idxmax()]
    
    # Define custom color palette for the sources
    palette = {
        'source2': '#aec7e8',  # Pastel Blue
        'source3': '#ffbb78',  # Pastel Orange
        'source4': '#ff9896',  # Pastel Red
        'source5': '#98df8a',  # Pastel Green
        'source6': '#c5b0d5',  # Pastel Purple
        'source7': '#c49c94',  # Pastel Brown
        'source10': '#f7b6d2',  # Pastel Pink
    }

    # Define custom marker dictionary for the methods
    markers = {
        'MAE ViT-B16': '*',
        'iTPN HiViT-B16': 'o',
        'DINO ViT-B16': 's',
        'DINOv2 ViT-B16': 'D',
        'Cell Profiler': '^',
    }

    # Set the style and context for the plot
    sns.set(style="whitegrid", context="talk")

    # Create subplots with 2 plots per row
    num_methods = len(methods)
    num_cols = 2
    num_rows = (num_methods + num_cols - 1) // num_cols  # Calculate the number of rows needed
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(14 * num_cols, 7 * num_rows), sharey=True)

    # Flatten the axes array for easy iteration
    axes = axes.flatten()

    # Iterate over each method and create a subplot
    for i, (ax, method) in enumerate(zip(axes, methods)):
        # Filter the dataset to include only rows where the method is the current method or Cell Profiler
        df_method = df[(df['method'] == method) | (df['method'] == 'Cell Profiler')]

        # Identify numeric columns
        numeric_cols = df_method.select_dtypes(include=['number']).columns.tolist()
        
        # Include the columns needed for grouping
        numeric_cols.extend(['source', 'combination', 'method'])
        
        # Compute the mean values for each combination of source and combination across all methods
        mean_df = df_method[numeric_cols].groupby(['source', 'combination', 'method']).mean().reset_index()

        # Create the scatter plot with increased icon size
        scatter = sns.scatterplot(ax=ax, data=mean_df, x=xx, y=yy, hue='source', style='method', palette=palette, markers=markers, s=400, edgecolor='w', linewidth=0.5)

        # Customize the legend to show only sources with square symbols
        handles, labels = scatter.get_legend_handles_labels()
        source_labels = [label for label in labels if label in palette.keys()]
        source_handles = [Line2D([0], [0], marker='s', color='w', markerfacecolor=palette[label], markersize=15) for label in source_labels]

        # Sort source labels and handles
        sorted_sources = sorted(zip(source_labels, source_handles), key=lambda x: int(x[0].replace('source', '')))
        source_labels, source_handles = zip(*sorted_sources)

        if i == 0:
            # Add legends for sources in the first subplot
            ax.legend(source_handles, source_labels, title=None, fontsize='26', loc='upper left', frameon=True, prop={'weight': 'bold'})
        else:
            # Hide the legend for other subplots
            ax.legend().set_visible(False)

        # Titles and labels
        # ax.set_title(f'{method}', fontsize=22, weight='bold')

        if xx == 'mAP_pnsb':
            ax.set_xlabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=26, weight='bold')
        else:
            ax.set_xlabel(xx, fontsize=26, weight='bold')

        if yy == 'mAP_nscb':
            ax.set_ylabel('mAP NSCB', fontsize=26, weight='bold')
        elif yy == 'mAP_pnsb':
            ax.set_ylabel('mean mAP Phenotypic Distinctiveness (PNSB)', fontsize=26, weight='bold')
        elif yy == 'accuracy':
            ax.set_ylabel('Accuracy', fontsize=26, weight='bold')
        else:
            ax.set_ylabel(yy, fontsize=26, weight='bold')

        # Remove the grid
        ax.grid(False)
        
        # Increase tick number sizes
        ax.tick_params(axis='both', which='major', labelsize=26)

    # Remove any empty subplots
    for ax in axes[num_methods:]:
        fig.delaxes(ax)

    # Adjust the grid and background
    plt.subplots_adjust(top=0.9)
    plt.tight_layout()

    # Save and show the plot
    os.makedirs("illustrations/figure_S01/", exist_ok=True)
    plt.savefig(f"illustrations/figure_S01/ablation_cell_profiler_vs_ssl_xx_{xx}_yy_{yy}.png", dpi=400, transparent=True)
    plt.show()

################################################################################
# Figure S03.                                                                  #
################################################################################

    
def natural_sort_key(s):
    """ Sort strings in a natural/alphanumeric way """
    return [int(text) if text.isdigit() else text.lower() for text in re.split('(\d+)', s)]

def generate_large_palette(num_colors):
    """ Generate a large palette with distinct colors and shuffle them """
    cmap = plt.get_cmap('tab20b')  # You can choose other colormaps like 'tab20', 'tab20c', etc.
    colors = cmap(np.linspace(0, 1, num_colors))
    np.random.shuffle(colors)  # Shuffle the colors
    return colors

def Visualize_tSNE_moa_cross_harm(df_tSNE, meta_2='', legend_2=True, s=50, fig_size=(5, 5), fig_name='tsne_plot'):
    '''
    This function provides a scatter plot.
    Takes a data frame that has both meta_data and precomputed tSNE features.
    meta_2 is the column name to color the tSNE map accordingly.
    '''
    # Set global font to Helvetica
    # plt.rcParams['font.family'] = 'Helvetica'

    # Create the scatter plot with legend enabled to extract handles and labels
    fig, ax = plt.subplots(figsize=fig_size)

    # Get the Seaborn "pastel" palette
    pastel_palette = sns.color_palette("pastel")
    
    # Define a custom palette based on the unique values in meta_2
    unique_values = df_tSNE[meta_2].unique()
    Palette_2 = sns.color_palette([
        pastel_palette[1], 
        pastel_palette[2], 
        pastel_palette[3], 
        pastel_palette[4], 
        pastel_palette[5], 
        pastel_palette[6], 
        pastel_palette[7],
        '#f4c2c2', # Pastel Pink (custom)
        '#b5c58f', # Custom pastel olive color
        pastel_palette[8],
        pastel_palette[9],
        '#a1c9f4', # Pastel Blue (custom)
        '#ffdac1' # Pastel Coral (custom)
    ][:len(unique_values)])  # Ensure the palette has the same length as the unique values

    scatter = sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend='full', palette=Palette_2, s=s, ax=ax)
    
    # Extract the legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)  # Close the figure to avoid displaying it

    # Sort the handles and labels in alphabetical order
    sorted_handles_labels = sorted(zip(labels, handles), key=lambda x: x[0])
    labels, handles = zip(*sorted_handles_labels)

    # Create the scatter plot without the legend
    fig, ax = plt.subplots(figsize=fig_size)
    
    sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend=False, palette=Palette_2, s=s, ax=ax, zorder=2)
    
    # Remove axis names
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # Remove axis and frame
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    
    # Ensure the axis limits are symmetric around zero and add margin
    x_min, x_max = df_tSNE['tSNE1'].min(), df_tSNE['tSNE1'].max()
    y_min, y_max = df_tSNE['tSNE2'].min(), df_tSNE['tSNE2'].max()
    max_range = max(abs(x_min), abs(x_max), abs(y_min), abs(y_max))
    margin = 0.05 * max_range  # Add 5% margin
    ax.set_xlim(-max_range - margin, max_range + margin)
    ax.set_ylim(-max_range - margin, max_range + margin)
    
    # Save the scatter plot
    plt.tight_layout()
    os.makedirs('illustrations/figure_S03', exist_ok=True)
    plt.savefig(f"illustrations/figure_S03/{fig_name}.png", dpi=300, transparent=True)
    plt.show()
    
  
     # Convert labels to strings for sorting
    labels = [str(label) for label in labels]
    # Sort the handles and labels in natural/alphanumeric order
    sorted_handles_labels = sorted(zip(labels, handles), key=lambda x: natural_sort_key(x[0]))
    labels, handles = zip(*sorted_handles_labels)
    
    # Create a separate figure for the legend
    if legend_2:
        # Create a new figure for the legend
        fig_legend, ax_legend = plt.subplots(figsize=(10, 10))
        legend = ax_legend.legend(handles=handles, labels=labels, loc='center', markerscale=5, frameon=False, prop={'weight': 'bold'})
        ax_legend.axis('off')

        # Set Helvetica font for the legend
        # for text in legend.get_texts():
        #     text.set_fontname('Helvetica')

        # Save the legend
        plt.tight_layout()
        
        fig_legend.savefig("illustrations/figure_S03/legend.png", dpi=300, transparent=True)
        plt.show()


def Visualize_tSNE2_moa_cross_harm(df_tSNE, meta_2='', legend_2=True, s=50, fig_size=(5, 5), fig_name='tsne_plot'):
    '''
    This function provides a scatter plot.
    Takes a data frame that has both meta_data and precomputed tSNE features.
    meta_2 is the column name to color the tSNE map accordingly.
    '''
    # Set global font to Helvetica
    # plt.rcParams['font.family'] = 'Helvetica'

    # Create the scatter plot with legend enabled to extract handles and labels
    fig, ax = plt.subplots(figsize=fig_size)

    # Define a custom palette based on the unique values in meta_2
    unique_values = df_tSNE[meta_2].unique()
    num_unique_values = len(unique_values)
    Palette_2 = generate_large_palette(num_unique_values)

    scatter = sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend='full', palette=Palette_2, s=s, ax=ax)
    
    # Extract the legend handles and labels
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)  # Close the figure to avoid displaying it

    # Sort the handles and labels in alphabetical order
    sorted_handles_labels = sorted(zip(labels, handles), key=lambda x: x[0])
    labels, handles = zip(*sorted_handles_labels)

    # Create the scatter plot without the legend
    fig, ax = plt.subplots(figsize=fig_size)
    
    sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_2, legend=False, palette=Palette_2, s=s, ax=ax, zorder=2)
    
    # Remove axis names
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # Remove axis and frame
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    
    # Ensure the axis limits are symmetric around zero and add margin
    x_min, x_max = df_tSNE['tSNE1'].min(), df_tSNE['tSNE1'].max()
    y_min, y_max = df_tSNE['tSNE2'].min(), df_tSNE['tSNE2'].max()
    max_range = max(abs(x_min), abs(x_max), abs(y_min), abs(y_max))
    margin = 0.05 * max_range  # Add 5% margin
    ax.set_xlim(-max_range - margin, max_range + margin)
    ax.set_ylim(-max_range - margin, max_range + margin)
    
    
    # Save the scatter plot
    plt.tight_layout()
    os.makedirs('illustrations/figure_S03/', exist_ok=True)
    plt.savefig(f"illustrations/figure_S03/{fig_name}.png", dpi=300, transparent=True)
    plt.show()
    
    # Convert labels to strings for sorting
    labels = [str(label) for label in labels]
    # Sort the handles and labels in natural/alphanumeric order
    sorted_handles_labels = sorted(zip(labels, handles), key=lambda x: natural_sort_key(x[0]))
    labels, handles = zip(*sorted_handles_labels)
    
    # Create a separate figure for the legend
    if legend_2:
        # Create a new figure for the legend
        fig_legend, ax_legend = plt.subplots(figsize=(50, 50))
        legend = ax_legend.legend(handles=handles, labels=labels, loc='center', markerscale=5, frameon=False, prop={'weight': 'bold'})
        ax_legend.axis('off')

        # Set Helvetica font for the legend
        # for text in legend.get_texts():
        #     text.set_fontname('Helvetica')

        # Save the legend
        plt.tight_layout()
        fig_legend.savefig("illustrations/figure_S03/legend.png", dpi=300, transparent=True)
        plt.show()
        
        
################################################################################
# Figure S05.                                                                  #
################################################################################

# Function to find overlap and differences
def find_overlap_and_diff(df, methods, top_10=False, based_on='compoundNumber'):
    targets = {}
    
    for method in methods:
        df_method = df[df['Metadata_method'] == method]
        
        if top_10:
            df_method = df_method.nlargest(20, 'mAP')
        
        targets[method] = df_method[[based_on, 'mAP']]
    
    return targets

def plot_dinos_against_rest(df, df_melted):
    plt.rcParams['font.size'] = 22
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titlesize'] = 22
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['xtick.labelsize'] = 18
    plt.rcParams['ytick.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 22

    custom_palette = {
        'Cell Profiler': sns.color_palette("pastel")[1],
        'MAE ViT-B16': sns.color_palette("pastel")[3],
        'iTPN HiViT-B16': sns.color_palette("pastel")[2],
        'DINO ViT-B16': sns.color_palette("pastel")[4],
        'DINOv2 ViT-B16': sns.color_palette("pastel")[0]
    }

    order = [
        'Cell Profiler',
        'MAE ViT-B16',
        'iTPN HiViT-B16',
        'DINO ViT-B16',
        'DINOv2 ViT-B16'
    ]
    pos_map = {name: i for i, name in enumerate(order)}

    def compute_pvalues(data, group1, group2):
        group1_data = data[data['comparison_method'] == group1]['value']
        group2_data = data[data['comparison_method'] == group2]['value']
        stat, pval = ttest_ind(group1_data, group2_data)
        return pval

    plt.figure(figsize=(12, 7))
    methods = df['method'].unique()

    box_pairs = [
        ("Cell Profiler", "DINO ViT-B16"),
        ("Cell Profiler", "DINOv2 ViT-B16"),
        ("MAE ViT-B16", "DINO ViT-B16"),
        ("MAE ViT-B16", "DINOv2 ViT-B16"),
        ("iTPN HiViT-B16", "DINO ViT-B16"),
        ("iTPN HiViT-B16", "DINOv2 ViT-B16")
    ]

    for i, method in enumerate(methods):
        plt.subplot(1, len(methods), i + 1)

        compounds = df[df['method'] == method]['broad_sample']
        data = df_melted[df_melted['broad_sample'].isin(compounds)].copy()
        
        ax = sns.boxplot(
            x='comparison_method',
            y='value',
            data=data,
            order=order,
            palette=custom_palette,
            showfliers=True,
            # width=0.6,
            flierprops=dict(
                marker='o',
                markersize=4,
                markerfacecolor='black',
                markeredgecolor='black',
                markeredgewidth=0.4,
                alpha=0.6
            )
        )

        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.xlabel('')
        plt.ylabel('')

        ax.set_xticklabels([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        y_data_max = data['value'].max()
        y_data_min = data['value'].min()
        y_range = y_data_max - y_data_min
        if y_range == 0:
            y_range = 1

        base_y = y_data_max + 0.05 * y_range
        step = 0.08 * y_range
        h = 0.03 * y_range

        for level, pair in enumerate(box_pairs):
            g1, g2 = pair
            pval = compute_pvalues(data, g1, g2)

            mantissa, exponent = f"{pval:.1e}".split("e")
            exponent = int(exponent)
            pval_text = rf"${mantissa}e^{{{exponent}}}$"

            x1 = pos_map[g1]
            x2 = pos_map[g2]

            y = base_y + level * step

            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, c='k')
            ax.text(
                (x1 + x2) / 2,
                y + h -  0.004* y_range,
                pval_text,
                ha='center',
                va='bottom',
                color='k',
                fontsize=12,
                fontweight='bold'
            )

        ax.set_ylim(top=base_y + len(box_pairs) * step + 2 * h)

        y_ticks = [round(tick, 2) for tick in list(ax.get_yticks()) if tick <= 1]
        y_ticks = [tick for tick in y_ticks if np.isclose(tick % 0.25, 0, atol=1e-8)]
        ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticklabels(['0.00', '0.25', '0.50', '0.75', '1.00'])
        ax.spines['left'].set_visible(True)
        ax.spines['left'].set_linewidth(1.2)
        ax.tick_params(
            axis='y',
            which='major',
            left=True,
            length=6,
            width=1.2,
            direction='out'
        )


    os.makedirs('illustrations/figure_S05/', exist_ok=True)
    plt.savefig('illustrations/figure_S05/comparison_box_plot.png', dpi=400, transparent=True)
    plt.show()

    
    
################################################################################
# Figure S06.                                                                  #
################################################################################

def create_and_save_bars_plots_poscon(plot_data, methods, control_types, totals, show_legend=True):
   
    plt.rcParams.update({
        # 'font.family': 'Helvetica',
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 20,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 20
    })

    # Define a custom pastel color palette
    custom_palette = {
        'Cell Profiler': sns.color_palette("pastel")[1],  # Orange pastel
        'MAE ViT-B16': sns.color_palette("pastel")[3],    # Pink pastel
        'iTPN HiViT-B16': sns.color_palette("pastel")[2], # Green pastel
        'DINO ViT-B16': sns.color_palette("pastel")[4],   # Purple pastel
        'DINOv2 ViT-B16': sns.color_palette("pastel")[0]  # Blue pastel
    }

    # Create the bar plot with the specified order of methods and custom palette
    plt.figure(figsize=(15, 5))
    sns.barplot(data=plot_data, x='Type', y='Count', hue='Metadata_method', palette=custom_palette, hue_order=methods)
    
    # Set labels and title
    plt.xlabel('Type of Positive Control')
    plt.ylabel('Average Percentage (%)')
    # plt.title('Average Control Counts Across All Sources')
    
    # Annotate bars with percentage inside the bars
    for p in plt.gca().patches:
        height = p.get_height()
        plt.gca().annotate(f'{height:.1f}%',
                           (p.get_x() + p.get_width() / 2., height),
                           ha='center', va='bottom', fontsize=12, color='black', xytext=(0, 0),
                           textcoords='offset points', fontweight='bold')
    
    # Set y-ticks to increment by 10
    plt.yticks(range(0, 101, 25))
    
    sns.despine()
    
    # Show legend if specified
    if show_legend:
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
    else:
        plt.legend().remove()

    plt.tight_layout()

    # Save the figure
    plt.savefig(f'illustrations/figure_S06/control_counts_mAP_0_75_average_leg_{show_legend}.svg', bbox_inches='tight', transparent=True)
    plt.show()

    
def create_and_save_violin_plots_poscon(plot_data, methods, control_types, totals):
    
    # Define a custom pastel color palette
    custom_palette = {
        'Cell Profiler': sns.color_palette("pastel")[1],  # Orange pastel
        'MAE ViT-B16': sns.color_palette("pastel")[3],    # Pink pastel
        'iTPN HiViT-B16': sns.color_palette("pastel")[2], # Green pastel
        'DINO ViT-B16': sns.color_palette("pastel")[4],   # Purple pastel
        'DINOv2 ViT-B16': sns.color_palette("pastel")[0]  # Blue pastel
    }

    # Use the Nature style
    plt.style.use('seaborn-poster')

    # Set Helvetica font
    plt.rcParams.update({
        # 'font.family': 'sans-serif',
        # 'font.sans-serif': 'Helvetica',
        'axes.labelsize': 24,
        'axes.titlesize': 22,
        'axes.labelweight': 'bold', # Make axis labels bold
        'xtick.labelsize': 14,
        'ytick.labelsize': 22,
        'legend.fontsize': 14,
        'axes.linewidth': 2.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
    })


    # Create a single figure with three subplots in one row
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), sharey=True)

    for ax, control_type in zip(axes, ['orf', 'cp', 'diverse']):
        # Filter data for the current control type
        control_data = plot_data[plot_data['Type'] == control_type]

        # Create the violin plot
        sns.violinplot(data=control_data, x='Metadata_method', y='mAP', order=methods, palette=custom_palette, cut=0, ax=ax)

        # Calculate and plot the means
        means = control_data.groupby('Metadata_method')['mAP'].mean().reindex(methods)
        sns.pointplot(data=control_data, x='Metadata_method', y='mAP', order=methods, estimator='mean', ci=None, color='black', markers='o', scale=0.5, ax=ax)

        # Calculate p-values between "Cell Profiler" and other methods
        p_values = {}
        cell_profiler_data = control_data[control_data['Metadata_method'] == 'Cell Profiler']['mAP']
        for method in methods:
            if method != 'Cell Profiler':
                method_data = control_data[control_data['Metadata_method'] == method]['mAP']
                if len(cell_profiler_data) > 0 and len(method_data) > 0:
                    _, p_value = ttest_ind(cell_profiler_data, method_data)
                    p_values[('Cell Profiler', method)] = p_value

        # Annotate plot with significance
        y_max = control_data['mAP'].max()
        y_step = (y_max - control_data['mAP'].min()) * 0.05
        for (method1, method2), p_value in p_values.items():
            x1, x2 = methods.index(method1), methods.index(method2)
            y, h = y_max + y_step, y_step
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=2.5, color='black')  # Increased line width
            # if p_value < 0.001:
            #     significance = '***'
            # elif p_value < 0.01:
            #     significance = '**'
            # elif p_value < 0.05:
            #     significance = '*'
            # else:
            #     significance = f'p={p_value:.2f}'  # Not significant, show p-value
            
            # Format p-value as e^{...}
            mantissa, exponent = f"{p_value:.1e}".split("e")
            exponent = int(exponent)
            significance = rf"${mantissa}e^{{{exponent}}}$"
            
            
            ax.text((x1 + x2) * 0.5, y + h, significance, ha='center', va='bottom', color='black', fontsize=16, fontweight='bold')  # Increased font size and bold

            y_max += y_step * 2

        # Set y-axis limits to start at 0 and extend beyond the max value
        ax.set_ylim(0.71, y_max + y_step * 2)

        # Set specific y-ticks
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])  # Only show 0.7, 0.8, 0.9, and 1.0

        # Set labels and title
        ax.set_xlabel('')
        ax.set_xticklabels([])
        if ax == axes[0]:
            ax.set_ylabel('mAP', fontsize=24)  # Changed y-axis label to mAP
        ax.set_title('')

        # Additional adjustments to match Nature style
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.set_ticks_position('left')
        ax.xaxis.set_ticks_position('bottom')
        ax.spines['bottom'].set_linewidth(3)  # Increased line width
        ax.spines['left'].set_linewidth(3)    # Increased line width
        ax.tick_params(width=3)               # Increased tick width

    # Adjust layout and save the figure
    plt.tight_layout()
    os.makedirs('illustrations/figure_S06/', exist_ok=True)
    plt.savefig(f'illustrations/figure_S06/mAP_violin_plots_combined_0_75.png', bbox_inches='tight', transparent=True, dpi=300)
    plt.show()



    
################################################################################
# Figure S07.                                                                  #
################################################################################


def bar_plots_src8(mAP_results, thresholds, ssl_methods, CP_Col, save_path='illustrations/figure_S07/part_b_bar_chart_distinction_methods_source8.png'):
    """
    Plots the distinction between SSL-specific and ACP-specific targets for different methods at various thresholds.

    Parameters:
    - mAP_results: Dictionary containing DataFrames for each threshold.
    - thresholds: List of threshold values.
    - ssl_methods: List of SSL methods (e.g. ['Method1', 'Method2']).
    - CP_Col: Column name for the ACP targets.
    - save_path: Path to save the figure.
    """
    
    plt.rcParams.update({
    'font.weight': 'bold',
    'font.size': 14,  # Increase the font size
    'axes.labelweight': 'bold',
    'axes.titlesize': 16,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    })
    
    # Initialize dictionaries to store data for all thresholds and methods
    common_bars = {method: [] for method in ssl_methods}
    distinct_col1_bars = {method: [] for method in ssl_methods}
    distinct_col2_bars = {method: [] for method in ssl_methods}

    for thr in thresholds:
        df = mAP_results[thr]
        for method in ssl_methods:
            # Calculate the overlap and distinction
            set_col1 = set(df[df.Metadata_method == method].Targets.values)
            set_col2 = set(df[df.Metadata_method == CP_Col].Targets.values)
            common_values = set_col1.intersection(set_col2)
            distinct_col1 = set_col1 - set_col2  # SSL-Specific
            distinct_col2 = set_col2 - set_col1  # ACP-Specific
            
            # Calculate lengths
            len_common = len(common_values)
            len_distinct_col1 = len(distinct_col1)
            len_distinct_col2 = len(distinct_col2)
            
            # Append data to lists
            common_bars[method].append(len_common)
            distinct_col1_bars[method].append(len_distinct_col1)
            distinct_col2_bars[method].append(len_distinct_col2)

    # Create subplots for each SSL method in a single row
    fig, axes = plt.subplots(1, len(ssl_methods), figsize=(14, 2), sharey=True)

    # Define the width of each bar and the positions
    bar_width = 0.7
    index = np.arange(len(thresholds))

    # Determine the maximum value for the y-axis to ensure all subplots share the same scale
    max_value = max([max(common_bars[method]) + max(distinct_col1_bars[method]) + max(distinct_col2_bars[method]) for method in ssl_methods])

    for i, method in enumerate(ssl_methods):
        ax = axes[i]  # Get the specific subplot for this method
        
        # Positions for this method's bars
        pos = index
        
        # Plot the stacked bars for this method
        ax.bar(pos, common_bars[method], bar_width, label='Common', color='#ff9999')
        ax.bar(pos, distinct_col2_bars[method], bar_width, bottom=common_bars[method], label='ACP-Specific', color='#99ff99')
        ax.bar(pos, distinct_col1_bars[method], bar_width, bottom=[i+j for i,j in zip(common_bars[method], distinct_col2_bars[method])], label='SSL-Specific', color='#66b3ff')
        
        # Set the x-axis labels and positions
        ax.set_xticks(index)
        ax.set_xticklabels([f'{thr:.2f}' for thr in thresholds])
        
        # Remove y-axis ticks for all subplots except the first one
        if i > 0:
            ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
        
        # Remove the legend
        ax.legend().set_visible(False)
        
        # Remove the frame
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(True)
        
        # Set the y-axis limits to be the same for all subplots
        ax.set_ylim(0, max_value)
        
        ax.grid(False)
        
        # Set the title for each subplot
        # ax.set_title(method)

    # Rotate x-axis labels for better readability
    for ax in axes:
        plt.sca(ax)
        plt.xticks(rotation=0)

    # Increase the space between subplots
    plt.tight_layout(pad=0.0, w_pad=2.0)

    # Save the figure with a transparent background
    plt.savefig(save_path, transparent=True)

    plt.show()
    

################################################################################
# Figure S09.                                                                  #
################################################################################

def plot_chart_dinov2_ablation(mAP_path, methods, mAP_thresholds, compound_pair, save_path='illustration/mAP_violin_plots.png', type_of_plot='violin',show_legend=False):
    """
    Creates a violin plot comparing different methods based on the mean Average Precision (mAP) values.

    Parameters:
    - mAP_path (str): Path to the CSV file containing mAP data.
    - methods (list): List of methods to include in the plot.
    - mAP_thresholds (list): List of mAP thresholds to filter the data.
    - compound_pair (dict): A dictionary for replacing values in the 'broad_sample' column.
    - save_path (str): Path to save the resulting plot image.
    """
    
    # Load and prepare the data
    melted_df = get_melted_df(mAP_path, mAP_Thr=mAP_thresholds[0])
    melted_df = melted_df.rename(columns={"Targets": "broad_sample"})
    melted_df.loc[melted_df['Metadata_Source'] == 'source5', 'broad_sample'] = melted_df.loc[melted_df['Metadata_Source'] == 'source5', 'broad_sample'].replace(compound_pair)

    # Filter the data to include only the specified methods
    melted_df = melted_df[melted_df['Metadata_method'].isin(methods)]

    # Ensure there are no NaN or Inf values in the mAP column
    melted_df = melted_df.dropna(subset=['mAP'])
    melted_df = melted_df[melted_df['mAP'].apply(lambda x: np.isfinite(x))]

    # Define a custom color palette
    custom_palette = {
        'DINOv2 ViT-B16 (one-source)': sns.color_palette("Set2")[0],  # First color from Set2
        'DINOv2 ViT-B16 (multi-source)': sns.color_palette("pastel")[0],  # Blue pastel
        'DINOv2 ViT-B16 (cross-batch no aug)': sns.color_palette("Set2")[1],  # Second color from Set2
        'DINOv2 ViT-B16 (cross-batch)': sns.color_palette("Set2")[7],  # Second color from Set2
        'DINOv2 ViT-B8 (multi-source)': sns.color_palette("Set2")[6],  # Third color from Set2
        'DINOv2 ViT-B16 (short sequence)': sns.color_palette("Set2")[3],  # Fourth color from Set2
        'DINOv2 ViT-S16 (multi-source)': sns.color_palette("Set2")[5]   # Fifth color from Set2
    }

    # Set the Seaborn style
    plt.style.use('seaborn-poster')

    plt.rcParams.update({
        'axes.labelsize': 24,
        'axes.titlesize': 22,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 14,
        'ytick.labelsize': 22,
        'legend.fontsize': 14,
        'axes.linewidth': 2.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
    })

    # Create the violin plot
    plt.figure(figsize=(10, 7))
    if type_of_plot=='violin':
        ax = sns.violinplot(data=melted_df, x='Metadata_method', y='mAP', order=methods, palette=custom_palette, cut=0)
    elif type_of_plot=='box_plot':
        ax = sns.boxplot(data=melted_df, x='Metadata_method', y='mAP', order=methods, palette=custom_palette, width=0.5,showfliers=False)
        
    # Calculate and plot the medians
    medians = melted_df.groupby('Metadata_method')['mAP'].median().reindex(methods)
    sns.pointplot(data=melted_df, x='Metadata_method', y='mAP', order=methods, estimator='median', ci=None, color='black', markers='o', scale=0.5, ax=ax)

    # Calculate p-values between "DINOv2 ViT-B16 (multi-source)" and other methods
    p_values = {}
    multi_source_data = melted_df[melted_df['Metadata_method'] == 'DINOv2 ViT-B16 (multi-source)']['mAP']
    for method in methods:
        if method != 'DINOv2 ViT-B16 (multi-source)':
            method_data = melted_df[melted_df['Metadata_method'] == method]['mAP']
            _, p_value = ttest_ind(multi_source_data, method_data)
            p_values[('DINOv2 ViT-B16 (multi-source)', method)] = p_value

    # Annotate plot with significance
    y_max = melted_df['mAP'].max()
    y_step = (y_max - melted_df['mAP'].min()) * 0.05

    for (method1, method2), p_value in p_values.items():
        x1, x2 = methods.index(method1), methods.index(method2)
        y, h = y_max + y_step, y_step
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, color='black')
        # if p_value < 0.001:
        #     significance = '***'
        # elif p_value < 0.01:
        #     significance = '**'
        # elif p_value < 0.05:
        #     significance = '*'
        # else:
        #     significance = f'p={p_value:.2f}'  # Not significant, show p-value
        
        # Format p-value as e^{...}
        mantissa, exponent = f"{p_value:.1e}".split("e")
        exponent = int(exponent)
        significance = rf"${mantissa}e^{{{exponent}}}$"
            
        ax.text((x1 + x2) * 0.5, y + h, significance, ha='center', va='bottom', color='black', fontsize=14, fontweight='bold')
        y_max += y_step * 2

    # Set y-axis limits to start at 0.7 and extend beyond 1
    ax.set_ylim(0.7, y_max + y_step * 2)

    # Set specific y-ticks
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])

    # Set labels and title
    plt.xlabel('')
    plt.ylabel('mAP')

    # Additional adjustments to match style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.tick_params(width=3)

    # Remove x-axis labels
    ax.set_xticklabels([''] * len(methods))

    # Remove horizontal grid lines
    ax.grid(False)

    # Add legend
    handles = [plt.Line2D([0], [0], color=custom_palette[method], lw=10) for method in methods]
    if show_legend:
        ax.legend(handles, methods, title="Methods", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save and show plot
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', transparent=True, dpi=300)
    plt.show()


        
################################################################################
# Figure S14.                                                                  #
################################################################################

    
def get_tSNE_SSL(df_d:pd.DataFrame(), meta_key='RAW_VALUE', nan_axis=0):
    '''
        takes a dataframe in which the feature columns should have "RAW_VALUE"
        returns dataframe with meta_data and t-SNE features 
    '''
    feature_names = get_feature_columns(df_d, key_v=meta_key) 
    if nan_axis==0: 
        df_d.dropna(subset=feature_names, axis=nan_axis, inplace=True) #"rows (axis=0)
        SSL_Features = df_d[feature_names]
    else:
        SSL_Features = df_d[feature_names]
        SSL_Features.dropna(axis=1, inplace=True) #"columns (axis=1)
    
     
    fit = TSNE(n_components=2,random_state=0, n_jobs=-1)
    tsne_map = fit.fit_transform(SSL_Features)
    tSNE_fram = {"tSNE1":tsne_map[:,0], "tSNE2":tsne_map[:,1]}
    df_tSNE= pd.DataFrame(tSNE_fram)
    #---build dataframe
    meta_header = [col for col in df_d.columns if meta_key not in col]
    return _prepend_meta_columns(df_tSNE, df_d, meta_header)

def get_feature_columns(df_d, key_v ='RAW_VALUE'):
    '''
        returns set of features
    '''
    feature_columns = [col for col in df_d.columns if key_v in col] 
    return feature_columns

def Visualize_tSNE_single_rxrx1(df_tSNE, meta_1='', legend_1=False, s=5, fig_size=(15, 5), save_path=None, save_legend_path=None):
    """
    This function provides a scatter plot.
    Takes a DataFrame that has both meta_data and precomputed tSNE features.
    meta_1 is the column name to color the tSNE map accordingly.
    
    Parameters:
        save_path (str): Optional path to save the figure with the scatter plot.
        save_legend_path (str): Optional path to save the legend as a separate figure.
    """

    # Create figure for scatter plot
    fig, axes = plt.subplots(1, 1, figsize=fig_size)

    # Scatter Plot
    Palette_1 = sns.color_palette(cc.glasbey_dark, n_colors=len(df_tSNE[meta_1].unique()))
    scatter1 = sns.scatterplot(data=df_tSNE, x="tSNE1", y="tSNE2", hue=meta_1, 
                               legend=legend_1, palette=Palette_1, s=s, ax=axes)

    # Remove axis labels
    axes.set_ylabel('')  # Remove y-axis label
    axes.set_xlabel('')  # Remove x-axis label

    if legend_1:
        handles, labels = scatter1.get_legend_handles_labels()
        
        # Set ncol for legend to 1 for a single column layout
        legend = axes.legend(handles, labels, 
                             bbox_to_anchor=(1.05, 0.5), loc='center left', 
                             title=meta_1, frameon=False, ncol=1, fontsize=14)

        # Make the legend items bold
        for text in legend.get_texts():
            text.set_fontweight('bold')

        # Ensure no frame is shown
        legend.get_frame().set_visible(False)

        # Save the legend in a separate figure
        legend_fig = plt.figure(figsize=(5, len(labels) * 0.4))  # Adjustable height based on the number of legend items
        legend_handle = legend_fig.legend(handles, labels, title=meta_1, frameon=False, 
                                           ncol=1, fontsize=10, title_fontsize=14)

        # Make the saved legend items bold
        for text in legend_handle.get_texts():
            text.set_fontweight('bold')

        # Ensure the legend figure background is transparent
        legend_handle.get_frame().set_facecolor('none')  # Transparent background
        legend_handle.get_frame().set_linewidth(0)  # No border

        plt.axis('off')  # Hide axes for the legend
        if save_legend_path:
            dir_name = os.path.dirname(save_legend_path)
            if dir_name and not os.path.exists(dir_name):
                os.makedirs(dir_name)
            legend_fig.savefig(save_legend_path, dpi=200, transparent=True, bbox_inches='tight')  # Save with tight bounding box

        plt.close(legend_fig)  # Close the legend figure to free up resources

    # Remove spines and ticks from the plot
    axes.set_facecolor('none')  # Set face color to transparent
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.xaxis.set_ticks([])  # Hide x ticks
    axes.yaxis.set_ticks([])  # Hide y ticks
    
    plt.tight_layout()
    
    # Save the figure with transparent background at 400 DPI if a save path is provided
    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name)
        plt.savefig(save_path, dpi=400, transparent=True, bbox_inches='tight')  # Save the figure with a transparent background

    plt.show()
    
    
def pipeline_tsne_eval_clusters_rxrx1(df_PC,type_of_cell,save_path,save_legend_path,tsne_on='experiment'):
        print('\nType of cell: ',type_of_cell)
        df_PC_cell = df_PC[df_PC['cell_type']==type_of_cell]
        tsne_batch_PC = get_tSNE_SSL(df_PC_cell)
        Visualize_tSNE_single_rxrx1(tsne_batch_PC,
                              meta_1=tsne_on,
                              legend_1=False,
                              s=30,
                              fig_size=(7,5),
                              save_path=save_path,
                              save_legend_path=save_legend_path)
        compounds_list = tsne_batch_PC.compound_id.unique()
        evaluate_clusters(tsne_batch_PC, compounds_list)