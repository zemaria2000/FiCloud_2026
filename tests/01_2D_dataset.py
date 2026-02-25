"""
    2D dataset experiments!
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
from munch import Munch
import logging
from decode import ClassificationTree
from ess.nn import FaissFlatL2NN, FaissHNSWFlatNN
from ess.utils import calculate_grid_coverage
from ess.ess import ess, esa
from scipy.stats.qmc import Sobol, scale
from shap import models
from ficloud.utils import load_dataset, load_base_model
from ficloud.test_models import ModelTester
import os

from ficloud.utils import calculate_performance_metrics, load_configs, jaccard_similarity_global, fidelity_score

# Set the style for the plots and some base configurations
sns.set_style("ticks")
# Set default figure size
plt.rcParams['figure.figsize'] = (10, 6)
# Set text sizes
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['font.size'] = 18
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['axes.edgecolor'] = 'black'

# Use LaTeX for rendering text
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = 'CMU'
# plt.rcParams['font.family'] = 'sans-serif'
# plt.rcParams['font.serif'] = 'CMU'
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

palettes = Munch()
palettes.blue_palette = sns.color_palette("Blues", 8)
palettes.red_palette = sns.color_palette("Reds", 8)
palettes.green_palette = sns.color_palette("Greens", 8)
palettes.grey_palette = sns.color_palette("Greys", 8)
palettes.yellow_palette = sns.color_palette("YlOrBr", 8)
palettes.custom_palette = [palettes.blue_palette[6], palettes.blue_palette[2], palettes.red_palette[5], palettes.red_palette[2], palettes.green_palette[5], palettes.green_palette[2], palettes.grey_palette[7], palettes.grey_palette[2]]


#############################################################################
############################ AUXILIARY FUNCTIONS ############################
#############################################################################

# Function that extracts the bounds for X1 and X2 for a given rule
def extract_rule_bounds(decode, rule: np.array, X1_max = np.inf, X1_min = -np.inf, X2_max = np.inf, X2_min = -np.inf):

    for i, idx in enumerate(rule):
        if i == 0:
            continue
        parent_idx = decode.PARENT[idx]

        # Retrieve value and target feature for the current rule
        parent_feature = decode.FEATURE[parent_idx]
        parent_value = decode.VALUE[parent_idx]

        if decode.LEFT[idx] == 1:
            if parent_feature == 0: # X1
                X1_max = min(X1_max, parent_value)
            else:  # X2
                X2_max = min(X2_max, parent_value)
        elif decode.LEFT[idx] == 0:
            if parent_feature == 0: # X1
                X1_min = max(X1_min, parent_value)
            else:  # X2
                X2_min = max(X2_min, parent_value)

    return X1_min, X1_max, X2_min, X2_max


# Function to extract, in the context of this dataset, the rules that lead to a leaf node predicting class 1
def extract_class_1_rules(decode):
    leaf_array = np.array(decode.LEAF)
    leaf_indices = np.where(leaf_array == 1)[0]
    paths = []

    for i, leaf_idx in enumerate(leaf_indices):

        current_path = [leaf_idx]

        while current_path[-1] != 0:
            parent_idx = decode.PARENT[current_path[-1]]
            current_path.append(parent_idx)

        paths.append(np.array(current_path[::-1]))


    # Extracting the rules for class 1
    class_1_rules = []
    for rule in paths:
        if decode.LEAF[rule[-1]] == 1 and decode.CLASS[rule[-1]] == 1:
            class_1_rules.append(rule)

    return class_1_rules


def metrics_calculator(bb_model, surr_model, X, y, sobolX):
    """
        Calculating the performance metrics
        Args:
            - bb_model: the black-box model we are trying to explain
            - surr_model: the surrogate model (DECODE in this case) that we are evaluating
            - X: the test set features
            - y: the test set labels
            - sobolX: the Sobol samples generated for evaluation purposes
    """

    # Original dataset predictions
    bb_preds = bb_model.predict(X)
    surr_preds = surr_model.predict(X)

    # Sobol preds
    bb_sobol_preds = bb_model.predict(sobolX)
    surr_sobol_preds = surr_model.predict(sobolX)

    # Calculating performance metrics - must be calculated in regards to the REAL predictions
    performance_metrics = calculate_performance_metrics(y, surr_preds)
    
    # XAI metrics
    # 1. jaccard and fidelity when the model is tested on the original dataset
    jaccard = jaccard_similarity_global(bb_model = bb_model, surr_model = surr_model, X = X, n_classes = 2, scaler = None)
    fidelity = fidelity_score(bb_preds, surr_preds)
    # 2. jaccard and fidelity when the model is tested on the Sobol dataset
    jaccard_sobol = jaccard_similarity_global(bb_model = bb_model, surr_model = surr_model, X = sobolX, n_classes = 2, scaler = None)
    fidelity_sobol = fidelity_score(bb_sobol_preds, surr_sobol_preds)

    # Putting those in the dictionary for the surrogate model metrics
    performance_metrics['jaccard'] = jaccard
    performance_metrics['fidelity'] = fidelity
    performance_metrics['jaccard_sobol'] = jaccard_sobol
    performance_metrics['fidelity_sobol'] = fidelity_sobol

    return performance_metrics

#############################################################################
#############################################################################
#############################################################################

configs = load_configs()
rng = np.random.default_rng(configs.seed)

decode_params = {
    'min_impurity_decrease': 0,
    'min_samples_split': 1,
    'criterium': 'log_loss',
    'max_depth': 7
}

# Auxiliary DFs
metrics_df = pd.DataFrame()

# Other auxiliary variables
dataset_names = ['banana', 'ripley', 'prnn_synth']
model_names = ['mlp', 'mlp', 'mlp']

if __name__ == '__main__':

    for dataset_name, model_name in zip(dataset_names, model_names):

        # Some base paths
        figures_path = os.path.join(configs.folders.figures, os.path.basename(__file__).split('.')[0], dataset_name)
        results_path = os.path.join(configs.folders.results, os.path.basename(__file__).split('.')[0], dataset_name)
        os.makedirs(figures_path, exist_ok = True)
        os.makedirs(results_path, exist_ok = True)

        ###########################################################################
        ############################# 1. LOAD DATASET #############################
        ###########################################################################

        # Load the base model
        model = load_base_model(model_name = model_name)

        # Retrieve its optimised parameters
        tester = ModelTester(model_name = model_name, dataset_name = dataset_name, use_folds = False)
        model = tester._load_opt_params(model)

        # Fit and evaluate baseline
        model.fit(tester.trainX, tester.trainY)
        baseline_preds = model.predict(tester.testX)
        baseline_metrics = calculate_performance_metrics(tester.testY, baseline_preds)
        baseline_metrics['model'] = model_name
        metrics_df = pd.concat([metrics_df, pd.DataFrame([baseline_metrics])], ignore_index = True)

        # Retrieving the original dataset coverage
        feature_bounds = np.vstack((np.min(tester.trainX, axis = 0), np.max(tester.trainX, axis = 0))).T
        original_coverage = calculate_grid_coverage(points = tester.trainX, bounds = feature_bounds, grid = 50)

        # 2. Plotting the original dataset just to save it and have a visual reference of it
        fig, ax = plt.subplots(figsize = (10, 6))
        ax.scatter(tester.trainX[tester.trainY == 0][:, 0], tester.trainX[tester.trainY == 0][:, 1], color = palettes.custom_palette[0], marker = 'o', label = 'Class 0', s = 10)
        ax.scatter(tester.trainX[tester.trainY == 1][:, 0], tester.trainX[tester.trainY == 1][:, 1], color = palettes.custom_palette[1], marker = 's', label = 'Class 1', s = 10)
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_xlim(1.1*np.min(tester.trainX[:, 0]), 1.1*np.max(tester.trainX[:, 0]))
        ax.set_ylim(1.1*np.min(tester.trainX[:, 1]), 1.1*np.max(tester.trainX[:, 1]))
        ax.legend()
        fig.savefig(os.path.join(figures_path, f'{dataset_name}_original_dataset.pdf'), dpi = 300)


        ###################################################################################
        ############################ 2. PLOT DECISION BOUNDARY ############################
        ###################################################################################
        
        grid_res = 1000
        fig, ax = plt.subplots(figsize = (10, 6))
        # Scattering the original point distribution
        ax.scatter(tester.trainX[tester.trainY == 0][:, 0], tester.trainX[tester.trainY == 0][:, 1], color = palettes.custom_palette[0], marker = 'o', label = 'Class 0', s = 10)
        ax.scatter(tester.trainX[tester.trainY == 1][:, 0], tester.trainX[tester.trainY == 1][:, 1], color = palettes.custom_palette[1], marker = 's', label = 'Class 1', s = 10)
        # Determining the decision boundary
        pad = 0.7
        x_min, x_max = tester.trainX[:, 0].min() - pad, tester.trainX[:, 0].max() + pad
        y_min, y_max = tester.trainX[:, 1].min() - pad, tester.trainX[:, 1].max() + pad
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, grid_res),
            np.linspace(y_min, y_max, grid_res),
        )
        if model_name in ['logreg', 'svm']:
            Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            # Plotting the decision boundary
            ax.contour(xx, yy, Z, levels=[0], colors = "red", linewidths = 2.5)
        else:
            Z = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
            # Plotting the decision boundary
            ax.contour(xx, yy, Z, levels=[0.5], colors = "red", linewidths = 2.5)   # 0.5 because we are using probabilities between 0-1
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_xlim(1.1*np.min(tester.trainX[:, 0]), 1.1*np.max(tester.trainX[:, 0]))
        ax.set_ylim(1.1*np.min(tester.trainX[:, 1]), 1.1*np.max(tester.trainX[:, 1]))
        ax.legend()
        fig.savefig(os.path.join(figures_path, f'{dataset_name}_decision_boundary.pdf'), dpi = 300)

        
        ######################################################################################
        ############################# 3. DECODE ORIGINAL DATASET #############################
        ######################################################################################

        decode_orig = ClassificationTree(model = model, scalerX = tester.scaler, scalerY = None,
                        dataset = tester.trainX,
                        targets = tester.trainY,
                        feature_names = ['X1', 'X2'],
                        target_names = ['Class 0', 'Class 1'],
                        feature_types = ['N', 'N'],
                        use_synth_ds = False,
                        log_level = logging.WARNING,
                        seed = configs.seed)
        decode_orig.fit(**decode_params)

        # Metrics for the original dataset!!
        decode_metrics = metrics_calculator(bb_model = model, surr_model = decode_orig, X = tester.testX, y = tester.testY, sobolX = tester.sobol_test_data)
        decode_metrics['model'] = f'decode_{model_name}'
        decode_metrics['ds_coverage'] = original_coverage
        decode_metrics['synth_ds_size'] = None
        decode_metrics['used_ds'] = 'original'         
        metrics_df = pd.concat([metrics_df, pd.DataFrame([decode_metrics])], ignore_index = True)


        #######################################################################################
        ###################### 4. DECODE ORIGINAL RULESET REPRESENTATION ######################
        #######################################################################################

        fig, ax = plt.subplots(figsize = (10, 6))
        ax.set_xlim(1.1*np.min(tester.trainX[:, 0]), 1.1*np.max(tester.trainX[:, 0]))
        ax.set_ylim(1.1*np.min(tester.trainX[:, 1]), 1.1*np.max(tester.trainX[:, 1]))
        ## LINES REPRESENTING DECODE RULES
        x1_min, x1_max = ax.get_xlim()
        x2_min, x2_max = ax.get_ylim()
        original_mask = np.zeros_like(xx, dtype = bool)
        class_1_rules = extract_class_1_rules(decode_orig)
        for rule in class_1_rules:
            x1_low_rule, x1_high_rule, x2_low_rule, x2_high_rule = extract_rule_bounds(decode_orig, rule, X1_max = x1_max, X1_min = x1_min, X2_max = x2_max, X2_min = x2_min)
            rect = Rectangle(
                (x1_low_rule, x2_low_rule),
                x1_high_rule - x1_low_rule,
                x2_high_rule - x2_low_rule,
                facecolor="lightgrey",
                edgecolor="none",
                alpha=0.5
            )
            ax.add_patch(rect)
        # Decision boundary
        if model_name in ['logreg', 'svm']:
            ax.contour(xx, yy, Z, levels=[0], colors = "red", linewidths = 2.5)
        else:
            ax.contour(xx, yy, Z, levels=[0.5], colors = "red", linewidths = 2.5)
        ax.scatter(tester.trainX[tester.trainY == 0][:, 0], tester.trainX[tester.trainY == 0][:, 1], color = palettes.custom_palette[0], marker = 'o',label = 'Class 0', s = 10)
        ax.scatter(tester.trainX[tester.trainY == 1][:, 0], tester.trainX[tester.trainY == 1][:, 1], color = palettes.custom_palette[1], marker = 's', label = 'Class 1', s = 10)
        fig.savefig(os.path.join(figures_path, f'{dataset_name}_decode_original.pdf'), dpi = 300)

        ######################################################################################
        ############################## 5. SYNTHETIC DS ANALYSIS ##############################
        ######################################################################################

        # Iterating over different sizes of the synthetic dataset generated through ESS
        for synth_ds_size in [100, 200, 500, 1000, 2000, 3000, 4000, 5000, 7500, 10000]:

            sampler = FaissFlatL2NN(dimension = tester.trainX.shape[1], seed = configs.seed)
            
            five_run_metrics = pd.DataFrame()

            for run in range(5):
                
                # Choose initial samples randomly from the training set
                init_indices = rng.choice(tester.trainX.shape[0], size = int(min(int(0.05*synth_ds_size), 0.1*tester.trainX.shape[0])), replace = False)
                init_samples = tester.trainX[init_indices]
                synth_samples = esa(
                            samples = init_samples,
                            bounds = feature_bounds,
                            n = synth_ds_size,
                            nn_instance = sampler)
                # Retrieve the sample coverage
                coverage = calculate_grid_coverage(points = synth_samples, bounds = feature_bounds, grid = 50)
                
                # PLOTTING THE SYNTHETIC DATASET GENERATED THROUGH ESS + THE MODEL'S DECISION BOUNDARY
                synth_preds = model.predict(synth_samples)

                if run == 0:
                    # Plotting the synthetic dataset
                    fig, ax = plt.subplots(figsize = (10, 6))
                    ax.scatter(synth_samples[synth_preds == 0][:, 0], synth_samples[synth_preds == 0][:, 1], color = palettes.custom_palette[0], marker = 'o', label = 'Class 0', s = 10)
                    ax.scatter(synth_samples[synth_preds == 1][:, 0], synth_samples[synth_preds == 1][:, 1], color = palettes.custom_palette[1], marker = 's', label = 'Class 1', s = 10)
                    # Decision boundary
                    if model_name in ['logreg', 'svm']:
                        ax.contour(xx, yy, Z, levels=[0], colors = "red", linewidths = 2.5)
                    else:
                        ax.contour(xx, yy, Z, levels=[0.5], colors = "red", linewidths = 2.5)
                    ax.set_xlabel('X1')
                    ax.set_ylabel('X2')
                    ax.set_xlim(np.min(tester.trainX[:, 0]), np.max(tester.trainX[:, 0]))
                    ax.set_ylim(np.min(tester.trainX[:, 1]), np.max(tester.trainX[:, 1]))
                    ax.legend()
                    fig.savefig(os.path.join(figures_path, f'{dataset_name}_synth_dataset.pdf'), dpi = 300)

                # FITTING AND EVALUATING DECODE WITH THE SYNTHETIC DATASET
                decode = ClassificationTree(model = model, scalerX = tester.scaler, scalerY = None,
                                dataset = synth_samples,
                                targets = synth_preds,
                                feature_names = ['X1', 'X2'],
                                target_names = ['Class 0', 'Class 1'],
                                feature_types = ['N', 'N'],
                                use_synth_ds = False,
                                log_level = logging.WARNING,
                                seed = configs.seed)
                decode.fit(**decode_params)
                
                # Metrics
                decode_metrics = metrics_calculator(bb_model = model, surr_model = decode, X = tester.testX, y = tester.testY, sobolX = tester.sobol_test_data)
                decode_metrics['model'] = f'decode_{model_name}'
                decode_metrics['ds_coverage'] = coverage
                decode_metrics['synth_ds_size'] = synth_ds_size
                decode_metrics['used_ds'] = 'synthetic' 
                five_run_metrics = pd.concat([five_run_metrics, pd.DataFrame([decode_metrics])], ignore_index = True)

                # 7. DECODE REPRESENTATION OF THE RULES
                if run == 0: # Just plotting the rules for the first run to avoid overcrowding the figures folder
                    
                    fig, ax = plt.subplots(figsize = (10, 6))

                    ax.set_xlim(1.1*np.min(tester.trainX[:, 0]), 1.1*np.max(tester.trainX[:, 0]))
                    ax.set_ylim(1.1*np.min(tester.trainX[:, 1]), 1.1*np.max(tester.trainX[:, 1]))

                    ## LINES REPRESENTING DECODE RULES
                    x1_min, x1_max = ax.get_xlim()
                    x2_min, x2_max = ax.get_ylim()
                    original_mask = np.zeros_like(xx, dtype = bool)
                    class_1_rules = extract_class_1_rules(decode)
                    for rule in class_1_rules:
                        x1_low_rule, x1_high_rule, x2_low_rule, x2_high_rule = extract_rule_bounds(decode, rule, X1_max = x1_max, X1_min = x1_min, X2_max = x2_max, X2_min = x2_min)
                        rect = Rectangle(
                            (x1_low_rule, x2_low_rule),
                            x1_high_rule - x1_low_rule,
                            x2_high_rule - x2_low_rule,
                            facecolor="lightgrey",
                            edgecolor="none",
                            alpha=0.5
                        )
                        ax.add_patch(rect)

                    # Decision boundary
                    if model_name in ['logreg', 'svm']:
                        ax.contour(xx, yy, Z, levels=[0], colors = "red", linewidths = 2.5)
                    else:
                        ax.contour(xx, yy, Z, levels=[0.5], colors = "red", linewidths = 2.5)

                    ax.scatter(tester.trainX[tester.trainY == 0][:, 0], tester.trainX[tester.trainY == 0][:, 1], color = palettes.custom_palette[0], marker = 'o', label = 'Class 0', s = 10)
                    ax.scatter(tester.trainX[tester.trainY == 1][:, 0], tester.trainX[tester.trainY == 1][:, 1], color = palettes.custom_palette[1], marker = 's', label = 'Class 1', s = 10)

                    fig.savefig(os.path.join(figures_path, f'{dataset_name}_decode_synth_{synth_ds_size}.pdf'), dpi = 300)

            # Averaging the metrics over the 5 runs for each model and synthetic dataset size
            five_run_metrics_avg = five_run_metrics.groupby(['model', 'used_ds']).mean().reset_index()
            metrics_df = pd.concat([metrics_df, five_run_metrics_avg], ignore_index = True)


            # STORING AND SAVING ALL METRICS        
            metrics_df.to_csv(os.path.join(results_path, 'metrics_df.csv'), index = False)




