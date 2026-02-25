"""
    File where we run a small parametric test to evaluate, for each individual dataset, the dataset coverage of the synthetic dataset generated through the ESS methodology. This is to ensure that the synthetic datasets generated for each of the studied datasets are of good quality and can be used for training DECODE in the subsequent performance tests.
    Note that for datasets with larger number of dimensions, to achieve a great coverage we need a massive amount of synthetic samples, which may not be computationally feasible... Additionally, the coverage depends on the grid where we are evaluating the points.
"""

import numpy as np
import pandas as pd
from ess.nn import FaissFlatL2NN, FaissHNSWFlatNN
from ess.utils import calculate_grid_coverage
from ess.ess import ess, esa
import os, yaml
from munch import Munch
from ficloud.utils import load_dataset
import tqdm

# Loading the configs
with open('configs.yaml', 'r') as f:
    configs = yaml.safe_load(f)
    configs = Munch.fromDict(configs)


if __name__ == '__main__':

    df = pd.DataFrame()
    results_path = os.path.join(configs.folders.results, os.path.basename(__file__).split('.')[0])
    os.makedirs(results_path, exist_ok = True)

    for dataset_name in tqdm.tqdm(configs.datasets, desc = 'Datasets', leave = False):

        # Loading the original dataset
        X, _, _, _, _, _ = load_dataset(dataset_name, use_folds = False)
        original_coverage = calculate_grid_coverage(points = X, bounds = np.vstack((np.min(X, axis = 0), np.max(X, axis = 0))).T, grid = 10)
        
        rng = np.random.default_rng(seed = configs.seed)
        sampler = FaissFlatL2NN(dimension = X.shape[1], seed = configs.seed)

        for n_samples in tqdm.tqdm([100, 200, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000], desc = 'Sizes'):
            
            results = {}

            # Generating the synthetic dataset through ESS
            init_indices = rng.choice(X.shape[0], size = min(int(n_samples*0.05), X.shape[0]), replace = False)
            init_samples = X[init_indices]
            feature_bounds = np.vstack((np.min(X, axis = 0), np.max(X, axis = 0))).T
            synth_samples = esa(
                samples = init_samples,
                bounds = feature_bounds,
                n = n_samples,
                nn_instance = sampler)
            # Evaluating the coverage of the synthetic dataset with respect to the original dataset
            coverage = calculate_grid_coverage(points = synth_samples, bounds = feature_bounds, grid = 10)
            
            results['n_samples'] = n_samples
            results['coverage'] = coverage
        
            results['original_coverage'] = original_coverage
            results['dataset'] = dataset_name

            df = pd.concat([df, pd.DataFrame(results, index = [0])], ignore_index = True)
            
        df.to_csv(os.path.join(results_path, 'synthetic_ds_coverage.csv'), index = False)