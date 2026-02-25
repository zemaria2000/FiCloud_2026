"""
    File focused on conducting some tests using SHAP analysis. The goal here is to prove that leveraging a synthetic dataset, the DECODE model will be better aligned with the SHAP analysis conducted to the baseline model, through the sobol-sampled test dataset, compared to the DECODE trained only on the original dataset. This is to show that leveraging a synthetic dataset, we can train a DECODE model that is more aligned with the true model behaviour.
"""

# NOTE: Falta ainda fazer uma forma de escolher o tamanho adequado para o dataset sintético!!!

import numpy as np
import pandas as pd
import os, yaml
from munch import Munch
from ficloud.test_models import ModelTester
import shap

from ficloud.utils import load_base_model

with open('configs.yaml', 'r') as f:
    configs = yaml.safe_load(f)
    configs = Munch.fromDict(configs)


##########################################################################
######################## AUXILIARY SHAP FUNCTIONS ########################
##########################################################################

def get_shap_values(samples, explainer):
    """
        Computing global SHAP values for a specific dataset (inadvertently, it creates also individual local values for each specific sample)
        Args:
            samples (np.ndarray): The input data samples
            explainer: shap explainer instance
        Returns:
            global_shap_values (np.ndarray): The global SHAP values for the input data
            local_shap_values (np.ndarray): The local SHAP values for the input data
    """

    # Get the shap_values
    shap_values = explainer(samples)
    shap_values = np.squeeze(shap_values.values)
    # NOTE: the shape of the shap_values will essentially be (N_samples(input_data), N_features(input_data), N_classes output by model)

    # Get the average shap_values per class + global shap values for the dataset
    global_shap_values = np.sum(np.abs(shap_values), axis = 0)/shap_values.shape[0]
    local_shap_values = shap_values

    return global_shap_values, local_shap_values


rng = np.random.default_rng(seed = configs.seed)

decode_hyperparams = {
    'max_depth': int(configs.decode_hyperparams.max_depth),
    'min_samples_split': int(configs.decode_hyperparams.min_samples_split),
    'min_impurity_decrease': float(configs.decode_hyperparams.min_impurity_decrease),
    'criterium': str(configs.decode_hyperparams.criterium),
}

results_path = os.path.join(configs.folders.results, os.path.basename(__file__).split('.')[0])
os.makedirs(results_path, exist_ok = True)

if __name__ == '__main__':

    for dataset_name in configs.datasets:

        for model_name in configs.baseline_models:
        
            ###################################################################
            #################### 1. BASELINE MODEL FITTING ####################
            ###################################################################

            # Instantiate a model tester object for the dataset - no CV needed
            model_tester = ModelTester(model_name = model_name, dataset_name = dataset_name, use_folds = False)
            # Loading the optimised hyperparameters
            base_model = load_base_model(model_name = model_name)
            model = model_tester._load_opt_params(base_model)
            # Baseline model fitting
            model, _ = model_tester.fit_baseline_no_cv(model)

            ###################################################################
            #################### 2. BASELINE SHAP ANALYSIS ####################
            ###################################################################

            # 2.1. BASELINE W/ TRAIN DATASET
            # Choose a set of background samples
            background_idx = rng.choice(np.arange(model_tester.trainX.shape[0]), size = int(0.05*model_tester.trainX.shape[0]), replace = False)
            background_samples = model_tester.trainX[background_idx]
            if model_tester.scaler is not None:
                background_samples_scaled, trainX_scaled = background_samples.copy(), model_tester.trainX.copy()
                background_samples_scaled[:, model_tester.num_feature_idx] = model_tester.scaler.transform(background_samples[:, model_tester.num_feature_idx])
                trainX_scaled[:, model_tester.num_feature_idx] = model_tester.scaler.transform(trainX_scaled[:, model_tester.num_feature_idx])
            else:
                background_samples_scaled = background_samples
                trainX_scaled = model_tester.trainX
            # Instantiate the explainer
            masker = shap.maskers.Independent(background_samples_scaled)
            explainer = shap.Explainer(model.predict, masker)
            # Compute importances
            base_shap_values_train, _ = get_shap_values(samples = trainX_scaled, explainer = explainer)
            base_shap_values_train = base_shap_values_train/np.sum(base_shap_values_train) # Averaging the absolute shap values across the classes (if multiclass) to get a single importance value per feature

            # 2.2. BASELINE W/ SOBOL-SAMPLED DATASET
            background_idx = rng.choice(np.arange(model_tester.sobol_test_data.shape[0]), size = int(0.05*model_tester.trainX.shape[0]), replace = False)
            background_samples = model_tester.sobol_test_data[background_idx]
            if model_tester.scaler is not None:
                background_samples_scaled, sobol_test_data_scaled = background_samples.copy(), model_tester.sobol_test_data.copy()
                background_samples_scaled[:, model_tester.num_feature_idx] = model_tester.scaler.transform(background_samples[:, model_tester.num_feature_idx])
                sobol_test_data_scaled[:, model_tester.num_feature_idx] = model_tester.scaler.transform(sobol_test_data_scaled[:, model_tester.num_feature_idx])
            else:
                background_samples_scaled = background_samples
                sobol_test_data_scaled = model_tester.sobol_test_data
            # Instantiate the explainer
            masker = shap.maskers.Independent(background_samples_scaled)
            explainer = shap.Explainer(model.predict, masker)
            # Compute importances
            base_shap_values_sobol, _ = get_shap_values(samples = sobol_test_data_scaled, explainer = explainer)
            base_shap_values_sobol = base_shap_values_sobol/np.sum(base_shap_values_sobol) 


            ###################################################################
            ################## 3. DECODE IMPORTANCE ANALYSIS ##################
            ###################################################################   

            # 3.1. DECODE TRAINED WITH REGULAR DATASET - 'orig' typology
            decode_orig, _ = model_tester.fit_decode_no_cv(baseline_model = model,
                                                           decode_params = decode_hyperparams,
                                                           typology = 'orig')
            # Compute decode feature importances
            decode_orig_imps = decode_orig.compute_feature_importance()


            # 3.2. DECODE TRAINED WITH SYNTHETIC DATASET - 'synth' typology
            try:
                synth_ds_size = int(configs.synth_ds_sizes[dataset_name])
            except:
                synth_ds_size = 10000
            decode_synth, _ = model_tester.fit_decode_no_cv(baseline_model = model,
                                                           decode_params = decode_hyperparams,
                                                           typology = 'synth',
                                                           synth_ds_size = synth_ds_size,
                                                           synth_ds_original_samples = 0.01*synth_ds_size)
            # Compute decode feature importances
            decode_synth_imps = decode_synth.compute_feature_importance()


            # 3.3. DECODE TRAINED WITH MIXED DATASET - 'mix' typology
            decode_mix, _ = model_tester.fit_decode_no_cv(baseline_model = model,
                                                           decode_params = decode_hyperparams,
                                                           typology = 'mix',
                                                           synth_ds_size = synth_ds_size,
                                                           synth_ds_original_samples = 0.01*synth_ds_size)
            # Compute decode feature importances
            decode_mix_imps = decode_mix.compute_feature_importance()

            ###################################################################
            ##################### 4. STORING THE RESULTS ######################
            ###################################################################               

            feature_names = model_tester.dataset_info['feature_names']
            imps = {
                'baseline_train': base_shap_values_train,
                'baseline_sobol': base_shap_values_sobol,
                'decode_orig': decode_orig_imps,
                'decode_synth': decode_synth_imps,
                'decode_mix': decode_mix_imps
            }
            df = pd.DataFrame(imps, index = feature_names).T
            df.to_csv(os.path.join(results_path, f'{dataset_name}_{model_name}_shap_importances.csv'))

            print('STOP')


            


