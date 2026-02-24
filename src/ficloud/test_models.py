"""
    Focused on model training and testing. Class to automate the training and testing of the different models on the different datasets in this repository 
"""

import numpy as np
from munch import Munch
from sklearn.ensemble import VotingClassifier
from decode import ClassificationTree
from sklearn.model_selection import StratifiedKFold
from ess.nn import FaissFlatL2NN, FaissHNSWFlatNN
from ess.utils import calculate_grid_coverage
from ess.ess import ess, esa
from copy import deepcopy
import pandas as pd
import os
import yaml
import tqdm

from .utils import load_configs, load_dataset, load_base_model, retrieve_optimised_params, calculate_performance_metrics, calculate_xai_metrics


class ModelTester:
    """
        Class dedicated to all model training functionalities.
    """

    def __init__(self, model_name: str, dataset_name: str, use_folds: bool = True):
        """
            Constructor for the ModelTrainer class, with each instance being tied to a specific model-dataset combination.
            Args:
                - model_name (str): name of the basline model to be used
                - dataset_name (str): name of the dataset
                - use_folds (bool): whether to use folds or not
        """

        self.model_name = model_name
        self.dataset_name = dataset_name
        self.use_folds = use_folds

        # Load configs
        self.configs = load_configs()

        # Loading the dataset 
        self.trainX, self.trainY, self.testX, self.testY, self.sobol_test_data, self.scaler = load_dataset(dataset_name, use_folds = use_folds)
        # Loading the additional information regarding the specific dataset
        with open(os.path.join(self.configs.folders.data, dataset_name.lower(), 'additional_info.yaml'), 'r') as f:
            dataset_info = yaml.safe_load(f)
        self.dataset_info = Munch.fromDict(dataset_info)
        self.num_feature_idx = [i for i, ft in enumerate(self.dataset_info.feature_types) if ft == 'N']
        self.cat_feature_idx = [i for i, ft in enumerate(self.dataset_info.feature_types) if ft == 'C']


    def _load_opt_params(self, model):
        """
            Function to load the optimised hyperparameters for the model-dataset combination
            Args:
                - model: model instance to set the optimised hyperparameters for
        """
        hyperparams = retrieve_optimised_params(self.model_name, self.dataset_name)
        model.set_params(**hyperparams)
        return model

    #######################################################################################
    ######################## AUXILIARY FUNCTION DATASET GENERATION ########################
    #######################################################################################

    def generate_synth_dataset(self, X, n_samples: int = 1000, n_original_samples: int = 20):
        """
            Auxiliary function that will allow us to generate a synthetic training dataset through ESS methodology
            Args:
                - X (np.ndarray): original training features matrix, of shape (n_samples, n_features)
                - n_samples (int): number os samples to be generated for the synthetic dataset
                - n_original_samples (int): number of original samples to be used for the ESS generation (we will sample these from the original training set)
        """
        
        # Random number generator for reproducibility
        rng = np.random.default_rng(self.configs.seed)

        # Choosing a set of original samples
        init_indices = rng.choice(int(X.shape[0]), size = int(n_original_samples), replace = False)
        init_samples = X[init_indices]

        # Synthetic dataset generation
        sampler = FaissFlatL2NN(dimension = X.shape[1], seed = self.configs.seed)
        feature_bounds = np.vstack((np.min(X, axis = 0), np.max(X, axis = 0))).T
        synth_samples = esa(
            samples = init_samples,
            bounds = feature_bounds,
            n = n_samples,
            nn_instance = sampler)
        
        # In case we have categorical features
        if len(self.num_feature_idx) != len(self.dataset_info.feature_types):
            # Continuous samples
            cont_samples = synth_samples[:, self.num_feature_idx]
            # Categorical samples
            cat_samples = np.zeros_like(synth_samples[:, self.cat_feature_idx])
            for i, ft in enumerate(self.cat_feature_idx):
                n_categories = len(np.unique(X[:, ft]))
                bins = np.linspace(feature_bounds[ft, 0], feature_bounds[ft, 1], n_categories + 1)  # Because we are technically under the "original feature bounds" (lowest cat - highest cat)
                cat_values = np.digitize(synth_samples[:, ft], bins) - 1
                cat_samples[:, i] = cat_values   
            # Generating the final synthetic dataset
            x_synth = np.zeros_like(synth_samples)
            x_synth[:, self.num_feature_idx] = cont_samples
            x_synth[:, self.cat_feature_idx] = cat_samples
        else:
            x_synth = synth_samples

        return x_synth


    #######################################################################################
    ############################### AUXILIARY FIT FUNCTIONS ###############################
    #######################################################################################

    def fit_baseline_no_cv(self, model):
        """
            Auxiliary function for us to fit and evaluate a specific model without cross-validation
            Args:
                - model: model instance to be fitted
        """
        if self.dataset_info.scaler:
            trainX_scaled, testX_scaled = deepcopy(self.trainX), deepcopy(self.testX)
            trainX_scaled[:, self.num_features_idx] = self.scaler.transform(trainX_scaled[:, self.num_features_idx])
            testX_scaled[:, self.num_features_idx] = self.scaler.transform(testX_scaled[:, self.num_features_idx])
        else:
            trainX_scaled, testX_scaled = deepcopy(self.trainX), deepcopy(self.testX)

        # Fitting the model
        model.fit(trainX_scaled, self.trainY)
        test_preds = model.predict(testX_scaled)

        # Evaluating the model
        test_metrics = calculate_performance_metrics(self.testY, test_preds)
        test_metrics['set'] = 'test'
        test_metrics['fold'] = None
        test_metrics['model'] = self.model_name

        return model, [test_metrics]
    

    def fit_baseline_with_cv(self, model):
        """
            Auxiliary function for us to fit and evaluate a specific model with cross-validation  
            Args:
                - model: model instance to be fitted
        """
        models, train_metrics, test_metrics = [], [], []
        for i, (trainX, trainY, testX, testY) in enumerate(zip(self.trainX, self.trainY, self.testX, self.testY)):
            # Scaling the data
            if self.dataset_info.scaler:
                trainX_scaled, testX_scaled = deepcopy(trainX), deepcopy(testX)
                trainX_scaled[:, self.num_feature_idx] = self.scaler.transform(trainX_scaled[:, self.num_feature_idx])
                testX_scaled[:, self.num_feature_idx] = self.scaler.transform(testX_scaled[:, self.num_feature_idx])
            else:
                trainX_scaled, testX_scaled = deepcopy(trainX), deepcopy(testX)
            current_model = deepcopy(model)
            current_model.fit(trainX_scaled, trainY)
            models.append(current_model)
            test_preds = current_model.predict(testX_scaled)
            # Getting the metrics
            test_metric = calculate_performance_metrics(testY, test_preds)
            test_metric['fold'] = i + 1
            test_metric['set'] = 'test'
            test_metric['model'] = self.model_name
            test_metrics.append(test_metric)
            # Just for safety 
            del current_model
        
        return models, test_metrics
    
    def fit_decode_no_cv(self, baseline_model, decode_params, typology: str = 'orig', **kwargs):
        """
            Auxiliary function for us to fit and evaluate a DECODE model without cross-validation
            Args:
                - baseline_model: baseline model instance to be used within DECODE. We assume the model is already fitted!!!
                - decode_params (dict): hyperparameters for DECODE
                - typology (str): whether to use the original training dataset ('orig'), a synthetic dataset generated through ESS methodology ('synth') or a mix of both ('mix') for fitting DECODE
        """
        # Preparing the dataset for DECODE based on typology
        if typology != 'orig':
            synth_samples = self.generate_synth_dataset(self.trainX, n_samples = kwargs.get('synth_ds_size', 1000), n_original_samples = min(kwargs.get('synth_ds_original_samples', 20), self.trainX.shape[0]))
            if typology == 'synth':
                self.train_dataset = synth_samples
                if self.scaler is not None:
                    synth_samples_scaled = synth_samples.copy()
                    synth_samples_scaled[:, self.num_feature_idx] = self.scaler.transform(synth_samples[:, self.num_feature_idx])
                else:
                    synth_samples_scaled = synth_samples
                self.train_targets = baseline_model.predict(synth_samples_scaled)
            elif typology == 'mix':
                self.train_dataset = np.vstack((self.trainX, synth_samples))
                self.train_targets = np.hstack((self.trainY, baseline_model.predict(synth_samples)))
        else:
            self.train_dataset = self.trainX
            self.train_targets = self.trainY

        # Fitting DECODE
        decode_model = ClassificationTree(model = baseline_model, 
                                          dataset = self.train_dataset,
                                          targets = self.train_targets,
                                          scalerX = self.scaler,
                                          feature_types = self.dataset_info.feature_types,
                                          feature_names = self.dataset_info.feature_names,
                                          seed = kwargs.get('seed', self.configs.seed))
        decode_model.fit(**decode_params)
        decode_test_preds = decode_model.predict(self.testX)

        # Evaluating DECODE
        decode_test_metrics = calculate_performance_metrics(self.testY, decode_test_preds)
        decode_test_metrics['set'] = 'test'
        decode_test_metrics['ds_coverage'] = calculate_grid_coverage(points = self.train_dataset, bounds = np.vstack((np.min(self.trainX, axis = 0), np.max(self.trainX, axis = 0))).T, grid = 10)
        decode_test_metrics['fold'] = None
        decode_test_metrics['model'] = f'DECODE_{self.model_name}_{typology}'
        # Getting the XAI metrics
        xai_sobol_metrics = calculate_xai_metrics(baseline_model, decode_model, self.sobol_test_data, len(np.unique(self.testY)), scaler = self.scaler, num_feature_indices = self.num_feature_idx)
        xai_test_metrics = calculate_xai_metrics(baseline_model, decode_model, self.testX, len(np.unique(self.testY)), scaler = self.scaler, num_feature_indices = self.num_feature_idx)
        xai_test_metrics = {f'test_{k}': v for k, v in xai_test_metrics.items()}
        decode_test_metrics.update(xai_sobol_metrics)
        decode_test_metrics.update(xai_test_metrics)

        return decode_model, [decode_test_metrics]


    def fit_decode_with_cv(self, baseline_models, decode_params, typology: str = 'orig', **kwargs):
        """
            Auxiliary function for us to fit and evaluate a DECODE model with cross-validation  
            Args:
                - baseline_models: list of baseline model instances to be used within DECODE. We assume the models are already fitted!!!
                - decode_params (dict): hyperparameters for DECODE
        """
        decode_models, decode_train_metrics, decode_test_metrics = [], [], []
        self.train_dataset, self.train_targets = [], []
        for i, (trainX, trainY, testX, testY) in enumerate(zip(self.trainX, self.trainY, self.testX, self.testY)):
            
            # Preparing the dataset for DECODE based on typology
            if typology != 'orig':
                synth_samples = self.generate_synth_dataset(trainX, n_samples = kwargs.get('synth_ds_size', 1000), n_original_samples = min(kwargs.get('synth_ds_original_samples', 20), trainX.shape[0]))
                if typology == 'synth':
                    self.train_dataset.append(synth_samples)
                    if self.scaler is not None:
                        synth_samples_scaled = synth_samples.copy()
                        synth_samples_scaled[:, self.num_feature_idx] = self.scaler.transform(synth_samples[:, self.num_feature_idx])
                    else:
                        synth_samples_scaled = synth_samples
                    self.train_targets.append(baseline_models[i].predict(synth_samples_scaled))
                elif typology == 'mix':
                    self.train_dataset.append(np.vstack((trainX, synth_samples)))
                    self.train_targets.append(np.hstack((trainY, baseline_models[i].predict(synth_samples))))
            else:
                self.train_dataset.append(trainX)
                self.train_targets.append(trainY)
            
            base_decode_model = ClassificationTree(model = baseline_models[i], 
                                                   dataset = self.train_dataset[i],
                                                   targets = self.train_targets[i],
                                                   scalerX = self.scaler,
                                                   feature_types = self.dataset_info.feature_types,
                                                   feature_names = self.dataset_info.feature_names,
                                                   seed = kwargs.get('seed', self.configs.seed))
            decode_model = deepcopy(base_decode_model)
            decode_model.fit(**decode_params)
            decode_models.append(decode_model)
            decode_test_preds = decode_model.predict(testX)
            # Getting the performance metrics
            decode_test_metric = calculate_performance_metrics(testY, decode_test_preds)
            decode_test_metric['fold'] = i + 1
            decode_test_metric['set'] = 'test'
            decode_test_metric['ds_coverage'] = calculate_grid_coverage(points = self.train_dataset[i], bounds = np.vstack((np.min(self.trainX[i], axis = 0), np.max(self.trainX[i], axis = 0))).T, grid = 10)
            decode_test_metric['model'] = f'DECODE_{self.model_name}_{typology}'
            decode_test_metrics.append(decode_test_metric)
            # Getting the XAI metrics
            xai_sobol_metrics = calculate_xai_metrics(baseline_models[i], decode_model, self.sobol_test_data, len(np.unique(self.testY[i])), scaler = self.scaler, num_feature_indices = self.num_feature_idx)
            xai_sobol_metrics = {f'sobol_{k}': v for k, v in xai_sobol_metrics.items()}
            xai_test_metrics = calculate_xai_metrics(baseline_models[i], decode_model, testX, len(np.unique(self.testY[i])), scaler = self.scaler, num_feature_indices = self.num_feature_idx)
            xai_test_metrics = {f'test_{k}': v for k, v in xai_test_metrics.items()}
            decode_test_metrics[-1].update(xai_sobol_metrics)
            decode_test_metrics[-1].update(xai_test_metrics)
            # Just for "safety"
            del decode_model
        
        return decode_models, decode_test_metrics
    


    #######################################################################################
    ################################ EVALUATION APPROACHES ################################
    #######################################################################################
    
    # 1. ONLY BASELINE MODELS
    def train_and_evaluate_baseline(self, use_cv: bool = False, use_opt_params: bool = False):
        """
            Function that will conduct training and evaluation on the given model-dataset combination, using the default training approach (no CV)
            Args:
        """
        self.use_cv = use_cv

        # Load model
        model = load_base_model(self.model_name)
        if use_opt_params:
            try:
                model = self._load_opt_params(model)
            except Exception as e:
                print(f"[WARNING]: Resetting to default hyperparameters for {self.model_name} on {self.dataset_name} due to the following error: {e}")
                pass
        
        # Option 1 - no cross-validation
        if not self.use_cv:
            model, test_metrics = self.fit_baseline_no_cv(model)
            self.model = model

        # Option 2 - cross-validation
        else:
            models, test_metrics = self.fit_baseline_with_cv(model)
            self.model = models

        return test_metrics


    # 2. DECODE WITH BASELINE MODELS
    def train_and_evaluate_decode(self, decode_params: dict, use_cv: bool = False, use_opt_params: bool = False, typology: str = 'orig', **kwargs):
        """
            Function to evaluate a DECODE model for a given model-dataset combination
            Args:
                - decode_params (dict): dictionary containing the DECODE hyperparameters to be used for training the DECODE model
                - use_cv (bool): whether to use cross-validation or not for training the DECODE
                - use_opt_params (bool): whether to use the optimised hyperparameters for the baseline model or not
                - typology (str): whether to use the original training dataset ('orig'), a synthetic dataset generated through ESS methodology ('synth') or a mix of both ('mix') for fitting DECODE
        """
        self.use_cv = use_cv

        # Load baseline model
        model = load_base_model(self.model_name)
        # Decode params
        if use_opt_params:
            # Baseline model optimised hyperparameters
            try:
                model = self._load_opt_params(model)
            except Exception as e:
                print(f"[WARNING]: Resetting to default hyperparameters for {self.model_name} on {self.dataset_name} due to the following error: {e}")
                pass
        
        # Option 1 - no cross-validation
        if not self.use_cv:
            # 1.1. Fit the baseline model + metrics
            model, test_metrics = self.fit_baseline_no_cv(model)
            self.model = model
            # 1.2. Fitting DECODE with the baseline model + metrics
            decode_model, decode_test_metrics = self.fit_decode_no_cv(self.model, decode_params, typology, **kwargs)
            self.decode_model = decode_model

        # Option 2 - cross-validation
        else:
            # 2.1. Fit the baseline models + metrics
            models, test_metrics = self.fit_baseline_with_cv(model)
            self.model = models
            # 2.2. Fitting DECODE with the baseline models + metrics
            decode_models, decode_test_metrics = self.fit_decode_with_cv(self.model, decode_params, typology, **kwargs)
            self.decode_models = decode_models

        return test_metrics, decode_test_metrics



if __name__ == '__main__':

    configs = load_configs()
    overall_results_df = pd.DataFrame()

    # Defining the base decode parameters
    decode_params = {
        'max_depth': 5,
        'min_samples_split': 1,
        'criterium': 'gini',
        'min_impurity_decrease': 1e-4
    }

    for dataset_name in tqdm.tqdm(configs.datasets, leave = False, desc = "Datasets"):
        
        for model_name in tqdm.tqdm(configs.baseline_models, desc = 'Models'):

            # Instantiating the model tester
            tester = ModelTester(model_name = model_name, dataset_name = dataset_name, use_folds = True)

            # Training and evaluating the baseline + DECODE models 
            base_test_metrics, decode_test_metrics = tester.train_and_evaluate_decode(decode_params = decode_params, use_cv = True, use_opt_params = True)

            # Storing the results in a DataFrame
            results_path = configs.folders.results
            results_df = pd.DataFrame(base_test_metrics + decode_test_metrics)
            results_df['dataset'] = dataset_name
            results_df.to_csv(os.path.join(results_path, f'{dataset_name}_{model_name}_results.csv'), index = False)

            # Also storing the overall results
            overall_results_df = pd.concat([overall_results_df, results_df], ignore_index = True)
            overall_results_df.to_csv(os.path.join(results_path, f'overall_results.csv'), index = False)