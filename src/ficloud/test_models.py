"""
    Focused on model training and testing. Class to automate the training and testing of the different models on the different datasets in this repository 
"""

import numpy as np
from munch import Munch
from sklearn.ensemble import VotingClassifier
from decode import ClassificationTree
from sklearn.model_selection import StratifiedKFold
from copy import deepcopy
import pandas as pd
import os
import yaml
import tqdm

from utils import load_configs, load_dataset, load_base_model, retrieve_optimised_params, calculate_performance_metrics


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

        # Load configs
        self.configs = load_configs()

        # Loading the dataset 
        self.trainX, self.trainY, self.testX, self.testY, self.scaler = load_dataset(dataset_name, use_folds = use_folds)
        # Loading the additional information regarding the specific dataset
        with open(os.path.join(self.configs.folders.data, dataset_name.lower(), 'additional_info.yaml'), 'r') as f:
            dataset_info = yaml.safe_load(f)
        self.dataset_info = Munch.fromDict(dataset_info)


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
    ############################### AUXILIARY FIT FUNCTIONS ###############################
    #######################################################################################

    def _fit_baseline_no_cv(self, model):
        """
            Auxiliary function for us to fit and evaluate a specific model without cross-validation
            Args:
                - model: model instance to be fitted
        """
        if self.dataset_info.scaler:
            feature_types = self.dataset_info.feature_types
            num_features_idx = [i for i, ft in enumerate(feature_types) if ft == 'N']
            trainX_scaled, testX_scaled = deepcopy(self.trainX), deepcopy(self.testX)
            trainX_scaled[:, num_features_idx] = self.scaler.transform(trainX_scaled[:, num_features_idx])
            testX_scaled[:, num_features_idx] = self.scaler.transform(testX_scaled[:, num_features_idx])
        else:
            trainX_scaled, testX_scaled = deepcopy(self.trainX), deepcopy(self.testX)

        # Fitting the model
        model.fit(trainX_scaled, self.trainY)
        train_preds = model.predict(trainX_scaled)
        test_preds = model.predict(testX_scaled)

        # Evaluating the model
        train_metrics = calculate_performance_metrics(self.trainY, train_preds)
        train_metrics['set'] = 'train'
        train_metrics['fold'] = None
        train_metrics['model'] = self.model_name
        test_metrics = calculate_performance_metrics(self.testY, test_preds)
        test_metrics['set'] = 'test'
        test_metrics['fold'] = None
        test_metrics['model'] = self.model_name

        return model, [train_metrics], [test_metrics]
    

    def _fit_baseline_with_cv(self, model):
        """
            Auxiliary function for us to fit and evaluate a specific model with cross-validation  
            Args:
                - model: model instance to be fitted
        """
        models, train_metrics, test_metrics = [], [], []
        for i, (trainX, trainY, testX, testY) in enumerate(zip(self.trainX, self.trainY, self.testX, self.testY)):
            # Scaling the data
            if self.dataset_info.scaler:
                feature_types = self.dataset_info.feature_types
                num_features_idx = [i for i, ft in enumerate(feature_types) if ft == 'N']
                trainX_scaled, testX_scaled = deepcopy(trainX), deepcopy(testX)
                trainX_scaled[:, num_features_idx] = self.scaler.transform(trainX_scaled[:, num_features_idx])
                testX_scaled[:, num_features_idx] = self.scaler.transform(testX_scaled[:, num_features_idx])
            else:
                trainX_scaled, testX_scaled = deepcopy(trainX), deepcopy(testX)
            current_model = deepcopy(model)
            current_model.fit(trainX_scaled, trainY)
            models.append(current_model)
            train_preds = current_model.predict(trainX_scaled)
            test_preds = current_model.predict(testX_scaled)
            # Getting the metrics
            train_metric = calculate_performance_metrics(trainY, train_preds)
            test_metric = calculate_performance_metrics(testY, test_preds)
            train_metric['fold'] = i + 1
            train_metric['set'] = 'train'
            train_metric['model'] = self.model_name
            test_metric['fold'] = i + 1
            test_metric['set'] = 'test'
            test_metric['model'] = self.model_name
            train_metrics.append(train_metric)
            test_metrics.append(test_metric)
            # Just for safety 
            del current_model
        
        return models, train_metrics, test_metrics
    
    def _fit_decode_no_cv(self, baseline_model, decode_params, **kwargs):
        """
            Auxiliary function for us to fit and evaluate a DECODE model without cross-validation
            Args:
                - baseline_model: baseline model instance to be used within DECODE. We assume the model is already fitted!!!
                - decode_params (dict): hyperparameters for DECODE
        """
        # Fitting DECODE
        decode_model = ClassificationTree(model = baseline_model, 
                                          dataset = self.trainX,
                                          targets = self.trainY,
                                          scalerX = self.scaler,
                                          feature_types = self.dataset_info.feature_types,
                                          feature_names = self.dataset_info.feature_names,
                                          seed = kwargs.get('seed', self.configs.seed))
        decode_model.fit(**decode_params)
        decode_train_preds = decode_model.predict(self.trainX)
        decode_test_preds = decode_model.predict(self.testX)

        # Evaluating DECODE
        decode_train_metrics = calculate_performance_metrics(self.trainY, decode_train_preds)
        decode_train_metrics['set'] = 'train'
        decode_train_metrics['fold'] = None
        decode_train_metrics['model'] = f'DECODE_{self.model_name}'
        decode_test_metrics = calculate_performance_metrics(self.testY, decode_test_preds)
        decode_test_metrics['set'] = 'test'
        decode_test_metrics['fold'] = None
        decode_test_metrics['model'] = f'DECODE_{self.model_name}'

        return decode_model, [decode_train_metrics], [decode_test_metrics]

    def _fit_decode_with_cv(self, baseline_models, decode_params, **kwargs):
        """
            Auxiliary function for us to fit and evaluate a DECODE model with cross-validation  
            Args:
                - baseline_models: list of baseline model instances to be used within DECODE. We assume the models are already fitted!!!
                - decode_params (dict): hyperparameters for DECODE
        """
        decode_models, decode_train_metrics, decode_test_metrics = [], [], []
        for i, (trainX, trainY, testX, testY) in enumerate(zip(self.trainX, self.trainY, self.testX, self.testY)):
            base_decode_model = ClassificationTree(model = baseline_models[i], 
                                                   dataset = trainX,
                                                   targets = trainY,
                                                   scalerX = self.scaler,
                                                   feature_types = self.dataset_info.feature_types,
                                                   feature_names = self.dataset_info.feature_names,
                                                   seed = kwargs.get('seed', self.configs.seed))
            decode_model = deepcopy(base_decode_model)
            decode_model.fit(**decode_params)
            decode_models.append(decode_model)
            decode_train_preds = decode_model.predict(trainX)
            decode_test_preds = decode_model.predict(testX)
            # Getting the metrics
            decode_train_metric = calculate_performance_metrics(trainY, decode_train_preds)
            decode_test_metric = calculate_performance_metrics(testY, decode_test_preds)
            decode_train_metric['fold'] = i + 1
            decode_train_metric['set'] = 'train'
            decode_train_metric['model'] = f'DECODE_{self.model_name}'
            decode_test_metric['fold'] = i + 1
            decode_test_metric['set'] = 'test'
            decode_test_metric['model'] = f'DECODE_{self.model_name}'
            decode_train_metrics.append(decode_train_metric)
            decode_test_metrics.append(decode_test_metric)
            # Just for "safety"
            del decode_model
        
        return decode_models, decode_train_metrics, decode_test_metrics
    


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
            model, train_metrics, test_metrics = self._fit_baseline_no_cv(model)
            self.model = model

        # Option 2 - cross-validation
        else:
            models, train_metrics, test_metrics = self._fit_baseline_with_cv(model)
            self.model = models

        return train_metrics, test_metrics


    # 2. DECODE WITH BASELINE MODELS
    def train_and_evaluate_decode(self, decode_params: dict, use_cv: bool = False, use_opt_params: bool = False):
        """
            Function to evaluate a DECODE model for a given model-dataset combination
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
            model, train_metrics, test_metrics = self._fit_baseline_no_cv(model)
            self.model = model
            # 1.2. Fitting DECODE with the baseline model + metrics
            decode_model, decode_train_metrics, decode_test_metrics = self._fit_decode_no_cv(self.model, decode_params)
            self.decode_model = decode_model

        # Option 2 - cross-validation
        else:
            # 2.1. Fit the baseline models + metrics
            models, train_metrics, test_metrics = self._fit_baseline_with_cv(model)
            self.model = models
            # 2.2. Fitting DECODE with the baseline models + metrics
            decode_models, decode_train_metrics, decode_test_metrics = self._fit_decode_with_cv(self.model, decode_params)
            self.decode_models = decode_models

        return train_metrics, test_metrics, decode_train_metrics, decode_test_metrics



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
            base_train_metrics, base_test_metrics, decode_train_metrics, decode_test_metrics = tester.train_and_evaluate_decode(decode_params = decode_params, use_cv = True, use_opt_params = True)

            # Storing the results in a DataFrame
            results_path = configs.folders.results
            results_df = pd.DataFrame(base_train_metrics + base_test_metrics + decode_train_metrics + decode_test_metrics)
            results_df['dataset'] = dataset_name
            results_df.to_csv(os.path.join(results_path, f'{dataset_name}_{model_name}_results.csv'), index = False)

            # Also storing the overall results
            overall_results_df = pd.concat([overall_results_df, results_df], ignore_index = True)
            overall_results_df.to_csv(os.path.join(results_path, f'overall_results.csv'), index = False)