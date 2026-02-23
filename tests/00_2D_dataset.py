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

# Models
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import yaml
import os

from ficloud.utils import calculate_performance_metrics, load_configs, jaccard_similarity_global, fidelity_score, correctness_score

# Set the style for the plots and some base configurations
sns.set_style("ticks")
# Set default figure size
plt.rcParams['figure.figsize'] = (10, 6)
# Set text sizes
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['font.size'] = 16
plt.rcParams['axes.linewidth'] = 1.0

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


def metrics_calculator(bb_model, surr_model, X, sobolX):

    # Original dataset predictions
    bb_preds = bb_model.predict(X)
    surr_preds = surr_model.predict(X)

    # Sobol preds
    bb_sobol_preds = bb_model.predict(sobolX)
    surr_sobol_preds = surr_model.predict(sobolX)

    # Calculating metrics
    performance_metrics = calculate_performance_metrics(bb_preds, surr_preds)
    jaccard = jaccard_similarity_global(bb_model = bb_model, surr_model = surr_model, X = sobolX, n_classes = 2)
    fidelity = fidelity_score(bb_sobol_preds, surr_sobol_preds)

    performance_metrics['jaccard'] = jaccard
    performance_metrics['fidelity'] = fidelity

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
    'max_depth': 5
}

# Defining a set of base models
models = {
          'logreg': LogisticRegression(solver = 'lbfgs', penalty = 'l2', C = 5, max_iter = 500, class_weight = 'balanced', random_state = configs.seed),
          'svm': SVC(kernel = 'rbf', C = 5, probability = True, class_weight = 'balanced', random_state = configs.seed),
          'knn': KNeighborsClassifier(n_neighbors = 25, weights = 'uniform', algorithm = 'auto', metric = 'euclidean'),
          'mlp': MLPClassifier(hidden_layer_sizes = (8, 4), activation = 'relu', solver = 'adam', random_state = configs.seed, max_iter = 1000)
          }

# Some base paths
figures_path = os.path.join(configs.folders.figures, os.path.basename(__file__).split('.')[0])
results_path = os.path.join(configs.folders.results, os.path.basename(__file__).split('.')[0])
os.makedirs(figures_path, exist_ok = True)
os.makedirs(results_path, exist_ok = True)

# Auxiliary DFs
metrics_df = pd.DataFrame()

if __name__ == '__main__':

    ###########################################################################
    ############################# 1. LOAD DATASET #############################
    ###########################################################################

    train = np.genfromtxt(os.path.join(configs.folders.datasets, 'ripley', 'SYNTH.TR'), skip_header=1)
    test  = np.genfromtxt(os.path.join(configs.folders.datasets, 'ripley', 'SYNTH.TE'), skip_header=1)

    trainX, trainY = train[:, :-1], train[:, -1]
    testX, testY = test[:, :-1], test[:, -1]
    X = np.concatenate((trainX, testX), axis=0)
    Y = np.concatenate((trainY, testY), axis=0)

    # Retrieving the original dataset coverage
    feature_bounds = np.vstack((np.min(X, axis = 0), np.max(X, axis = 0))).T
    original_coverage = calculate_grid_coverage(points = X, bounds = feature_bounds, grid = 50)

    # 2. Plotting the original dataset just to save it and have a visual reference of it
    fig, ax = plt.subplots(figsize = (10, 6))
    ax.scatter(X[Y == 0][:, 0], X[Y == 0][:, 1], color = palettes.custom_palette[0], label = 'Class 0', s = 10)
    ax.scatter(X[Y == 1][:, 0], X[Y == 1][:, 1], color = palettes.custom_palette[4], label = 'Class 1', s = 10)
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_xlim(np.min(X[:, 0]), np.max(X[:, 0]))
    ax.set_ylim(np.min(X[:, 1]), np.max(X[:, 1]))
    ax.legend()
    fig.savefig(os.path.join(figures_path, 'original_dataset.pdf'), dpi = 300)

    # 3. Defining a test dataset through sobol sampling to be used for evaluation
    test_sobol_samples = Sobol(d = X.shape[1], scramble = 'scramble', optimization = None, rng = rng).random(n = 1000)
    test_sobol_samples = scale(test_sobol_samples, l_bounds = 1.1*feature_bounds[:, 0], u_bounds = 1.1*feature_bounds[:, 1] + 1e-8)


    ###############################################################################################
    ############################# 2. TRAIN + EVALUATE ALL BASE MODELS #############################
    ###############################################################################################

    trained_models, countour_vals = {}, {}
    for model_name, model in models.items():
        model.fit(X, Y)
        preds = model.predict(X)
        metrics = calculate_performance_metrics(Y, preds)
        metrics['model'] = model_name
        metrics['ds_coverage'] = original_coverage
        metrics['synth_ds_size'] = None
        metrics_df = pd.concat([metrics_df, pd.DataFrame([metrics])], ignore_index = True)
        trained_models[model_name] = model


        ###################################################################################
        ############################ 3. PLOT DECISION BOUNDARY ############################
        ###################################################################################
        
        grid_res = 1000
        fig, ax = plt.subplots(figsize = (10, 6))
        # Scattering the original point distribution
        ax.scatter(X[Y == 0][:, 0], X[Y == 0][:, 1], color = palettes.custom_palette[0], label = 'Class 0', s = 10)
        ax.scatter(X[Y == 1][:, 0], X[Y == 1][:, 1], color = palettes.custom_palette[4], label = 'Class 1', s = 10)
        # Determining the decision boundary
        pad = 0.7
        x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
        y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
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
        # Storing the Z value for later use
        countour_vals[model_name] = Z
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_xlim(np.min(X[:, 0]), np.max(X[:, 0]))
        ax.set_ylim(np.min(X[:, 1]), np.max(X[:, 1]))
        ax.legend()
        fig.savefig(os.path.join(figures_path, f'{model_name}_decision_boundary.pdf'), dpi = 300)

        
        ######################################################################################
        ############################# 4. DECODE ORIGINAL DATASET #############################
        ######################################################################################

        decode_orig = ClassificationTree(model = model, scalerX = None, scalerY = None,
                        dataset = X,
                        targets = Y,
                        feature_names = ['X1', 'X2'],
                        target_names = ['Class 0', 'Class 1'],
                        feature_types = ['N', 'N'],
                        use_synth_ds = False,
                        log_level = logging.WARNING,
                        seed = configs.seed)
        decode_orig.fit(**decode_params)

        # Metrics for the original dataset!!
        decode_metrics = metrics_calculator(bb_model = model, surr_model = decode_orig, X = X, sobolX = test_sobol_samples)
        decode_metrics['model'] = f'decode_{model_name}'
        decode_metrics['ds_coverage'] = original_coverage
        decode_metrics['synth_ds_size'] = None
        decode_metrics['train_ds'] = 'original'         
        metrics_df = pd.concat([metrics_df, pd.DataFrame([decode_metrics])], ignore_index = True)


        #######################################################################################
        ###################### 5. DECODE ORIGINAL RULESET REPRESENTATION ######################
        #######################################################################################

        fig, ax = plt.subplots(figsize = (10, 6))
        ax.set_xlim(np.min(X[:, 0]), np.max(X[:, 0]))
        ax.set_ylim(np.min(X[:, 1]), np.max(X[:, 1]))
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
        ax.scatter(X[Y == 0][:, 0], X[Y == 0][:, 1], color = palettes.custom_palette[0], label = 'Class 0', s = 10)
        ax.scatter(X[Y == 1][:, 0], X[Y == 1][:, 1], color = palettes.custom_palette[4], label = 'Class 1', s = 10)
        fig.savefig(os.path.join(figures_path, f'{model_name}_decode_rules_original_ds.pdf'), dpi = 300)


    #######################################################################################
    ########################## 6. SYNTHETIC DS PARAMETERIC STUDY ##########################
    #######################################################################################   
    
    # Iterating over different sizes of the synthetic dataset generated through ESS
    for synth_ds_size in [100, 200, 500, 1000, 2000, 3000, 4000, 5000, 7500, 10000]:

        sampler = FaissFlatL2NN(dimension = X.shape[1], seed = configs.seed)
        
        five_run_metrics = pd.DataFrame()

        for run in range(5):
            
            # Choose initial samples randomly from the training set
            init_indices = rng.choice(X.shape[0], size = int(0.05*synth_ds_size), replace = False)
            init_samples = X[init_indices]
            synth_samples = esa(
                        samples = init_samples,
                        bounds = feature_bounds,
                        n = synth_ds_size,
                        nn_instance = sampler)
            # Retrieve the sample coverage
            coverage = calculate_grid_coverage(points = synth_samples, bounds = feature_bounds, grid = 50)
            
            # Iterating over the models
            for model_name, model, z in zip(trained_models.keys(), trained_models.values(), countour_vals.values()):

                # PLOTTING THE SYNTHETIC DATASET GENERATED THROUGH ESS + THE MODEL'S DECISION BOUNDARY
                synth_preds = model.predict(synth_samples)

                if run == 0:
                    # Plotting the synthetic dataset
                    fig, ax = plt.subplots(figsize = (10, 6))
                    ax.scatter(synth_samples[synth_preds == 0][:, 0], synth_samples[synth_preds == 0][:, 1], color = palettes.custom_palette[0], label = 'Class 0', s = 10)
                    ax.scatter(synth_samples[synth_preds == 1][:, 0], synth_samples[synth_preds == 1][:, 1], color = palettes.custom_palette[4], label = 'Class 1', s = 10)
                    # Decision boundary
                    if model_name in ['logreg', 'svm']:
                        ax.contour(xx, yy, z, levels=[0], colors = "red", linewidths = 2.5)
                    else:
                        ax.contour(xx, yy, z, levels=[0.5], colors = "red", linewidths = 2.5)
                    ax.set_xlabel('X1')
                    ax.set_ylabel('X2')
                    ax.set_xlim(np.min(X[:, 0]), np.max(X[:, 0]))
                    ax.set_ylim(np.min(X[:, 1]), np.max(X[:, 1]))
                    ax.legend()
                    fig.savefig(os.path.join(figures_path, f'{model_name}_synthetic_dataset_{synth_ds_size}_samples.pdf'), dpi = 300)

                # FITTING AND EVALUATING DECODE WITH THE SYNTHETIC DATASET
                decode = ClassificationTree(model = model, scalerX = None, scalerY = None,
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
                decode_metrics = metrics_calculator(bb_model = model, surr_model = decode, X = X, sobolX = test_sobol_samples)
                decode_metrics['model'] = f'decode_{model_name}'
                decode_metrics['ds_coverage'] = coverage
                decode_metrics['synth_ds_size'] = synth_ds_size
                decode_metrics['train_ds'] = 'synthetic' 
                five_run_metrics = pd.concat([five_run_metrics, pd.DataFrame([decode_metrics])], ignore_index = True)

                # 7. DECODE REPRESENTATION OF THE RULES
                if run == 0: # Just plotting the rules for the first run to avoid overcrowding the figures folder
                    
                    fig, ax = plt.subplots(figsize = (10, 6))

                    ax.set_xlim(np.min(X[:, 0]), np.max(X[:, 0]))
                    ax.set_ylim(np.min(X[:, 1]), np.max(X[:, 1]))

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
                        ax.contour(xx, yy, z, levels=[0], colors = "red", linewidths = 2.5)
                    else:
                        ax.contour(xx, yy, z, levels=[0.5], colors = "red", linewidths = 2.5)

                    ax.scatter(X[Y == 0][:, 0], X[Y == 0][:, 1], color = palettes.custom_palette[0], label = 'Class 0', s = 10)
                    ax.scatter(X[Y == 1][:, 0], X[Y == 1][:, 1], color = palettes.custom_palette[4], label = 'Class 1', s = 10)

                    fig.savefig(os.path.join(figures_path, f'{model_name}_decode_rules_synth_ds_{synth_ds_size}_samples.pdf'), dpi = 300)

        # Averaging the metrics over the 5 runs for each model and synthetic dataset size
        five_run_metrics_avg = five_run_metrics.groupby(['model', 'train_ds']).mean().reset_index()
        metrics_df = pd.concat([metrics_df, five_run_metrics_avg], ignore_index = True)

        # STORING AND SAVING ALL METRICS        
        metrics_df.to_csv(os.path.join(results_path, 'metrics_df.csv'), index = False)





