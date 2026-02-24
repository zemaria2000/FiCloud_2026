"""
    Script for evaluating the performance of the models and DECODE on the studied datasets
"""

# NOTE: Falta ainda fazer uma forma de escolher o tamanho adequado para o dataset!!

import numpy as np
import pandas as pd
import os, yaml
from munch import Munch
import tqdm

from ficloud.utils import load_dataset, calculate_xai_metrics, calculate_performance_metrics, load_base_model
from ficloud.test_models import ModelTester


with open('configs.yaml', 'r') as f:
    configs = yaml.safe_load(f)
    configs = Munch.fromDict(configs)

# Default DECODE hyperparams
decode_params = {
    'max_depth': int(configs.decode_hyperparams.max_depth),
    'min_samples_split': int(configs.decode_hyperparams.min_samples_split),
    'min_impurity_decrease': float(configs.decode_hyperparams.min_impurity_decrease),
    'criterium': str(configs.decode_hyperparams.criterium),
}

overall_results_df = pd.DataFrame()


if __name__ == '__main__':

    # Running the tests for all the datasets and all the models

    # for dataset_name in tqdm.tqdm(configs.datasets, leave = False, desc = "Datasets"):
    for dataset_name in ['hawks']:
        
        results_df = pd.DataFrame()
        avg_results_df = pd.DataFrame()
        results_path = os.path.join(configs.folders.results, os.path.basename(__file__).split('.')[0], dataset_name)

        for model_name in tqdm.tqdm(configs.baseline_models, desc = 'Models'):
            
            model_results_path = os.path.join(results_path, model_name)

            ###################################################################
            #################### 1. FITTING BASELINE MODEL ####################
            ###################################################################

            # Instantiating the model tester object
            tester = ModelTester(model_name = model_name, dataset_name = dataset_name, use_folds = True)

            # Load opt parameters for the baseline model
            base_model = load_base_model(model_name = model_name)
            model = tester._load_opt_params(base_model)

            # Fitting and evaluating the baseline model with cross-validation
            base_models, base_test_metrics = tester.fit_baseline_with_cv(model) 

            # Storing these results
            base_results_df = pd.DataFrame(base_test_metrics)

            ###################################################################
            #################### 2. FITTING DECODE MODELS #####################
            ###################################################################
            typ_results_df = pd.DataFrame()

            for ds_typology in ['orig', 'synth', 'mix']:

                # Getting the synthetic dataset size
                try:
                    synth_ds_size = int(configs.synth_ds_sizes[dataset_name])
                except:
                    synth_ds_size = 10000
                                
                # Training and evaluating the baseline + DECODE models 
                _, decode_test_metrics = tester.fit_decode_with_cv(baseline_models = base_models,
                                                                decode_params = decode_params, 
                                                                typology = ds_typology, 
                                                                synth_ds_size = int(min(synth_ds_size, 100000)), 
                                                                synth_ds_original_samples = 0.01*int(min(synth_ds_size, 100000)))
                aux_df = pd.DataFrame(decode_test_metrics)
                aux_df['typology'] = ds_typology
                os.makedirs(model_results_path, exist_ok = True)
                typ_results_df = pd.concat([typ_results_df, aux_df], ignore_index = True)


            results_df = pd.concat([results_df, pd.concat([pd.DataFrame(base_test_metrics), typ_results_df], ignore_index = True)], ignore_index = True)
            results_df['dataset'] = dataset_name
            avg_results_df = results_df.groupby(['model']).mean(numeric_only = True).reset_index()
            avg_results_df['dataset'] = dataset_name
            avg_results_df = avg_results_df.drop(columns = ['fold'])

            results_df.to_csv(os.path.join(model_results_path, f'fold_results.csv'), index = False)       
            avg_results_df.to_csv(os.path.join(results_path, f'avg_results.csv'), index = False)        
                