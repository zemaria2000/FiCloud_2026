"""
    Class that automates data pre-processing for the different used datasets in this repository
"""

import numpy as np
import os, yaml
import pandas as pd
from munch import Munch
import tqdm
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from sklearn.model_selection import StratifiedKFold
from .utils import load_configs
from pmlb import fetch_data
from scipy.stats.qmc import Sobol, scale
from ess.utils import calculate_grid_coverage


class PreProcess:

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.configs = load_configs()

    
    def _check_if_all_integers(self, arr: np.ndarray) -> bool:
        """
            Function to check if all values in a numpy array are integers (see https://github.com/EpistasisLab/pmlb/blob/master/pmlb/support_funcs.py)
            Args:
                - arr (np.ndarray): Input array.
            Returns:
                - bool: True if all values are integers, False otherwise.
        """
        return all(float(i).is_integer() for i in np.unique(arr))
    
    def _get_feature_types(self, X: np.ndarray) -> list:
        """
            Function to get the feature types of a dataset given its features matrix X. This is according to the same principle as stated in the repository - https://github.com/EpistasisLab/pmlb/blob/master/pmlb/support_funcs.py
            Args:
                - X (np.ndarray): Features matrix of shape (n_samples, n_features).
            Returns:
                - feature_types (list): List of feature types ('C' or 'N') for each feature.
        """
        # Cleaning potential rows with nan values
        X = X[~np.isnan(X).any(axis = 1)]
        n_features = X.shape[1]

        feature_types = []
        for i in range(n_features):
            if not self._check_if_all_integers(X[:, i]):
                feature_types.append('N')
            else:
                unique_values = np.unique(X[:, i])
                if len(unique_values) <= 10:
                    feature_types.append('C')
                else:
                    feature_types.append('N')
        
        return feature_types
    

    def pre_process(self, store_data: bool = True, **kwargs):
        """
            Function that will conduct the pre-processing of the datasets that are available in this study
            Args:
                - store_data (bool): Whether to store the pre-processed data.
                - **kwargs: Additional keyword arguments for pre-processing.
        """

        # NOTE: Ripley + Hawks datasets will have some different procedures!
        np.random.seed(kwargs.get('seed', self.configs.seed))

        # 1. DATA LOADING - adapted to PMLB benchmark repository datasets except for hawks and ripley
        if self.dataset_name.lower() == 'ripley':
            train = np.genfromtxt(os.path.join(self.configs.folders.datasets, 'ripley', 'SYNTH.TR'), skip_header=1)
            test  = np.genfromtxt(os.path.join(self.configs.folders.datasets, 'ripley', 'SYNTH.TE'), skip_header=1)
            x = np.concatenate((train, test), axis = 0)
            self.ds = pd.DataFrame(x, columns = ['x1', 'x2', 'target'])
            self.ds['target'] = self.ds['target'].astype(int)
        elif self.dataset_name.lower() != 'hawks':
            self.ds = fetch_data(self.dataset_name)
        else:
            self.ds = pd.read_csv(os.path.join(self.configs.folders.datasets, self.dataset_name.lower(), 'hawks.tsv'), sep = '\t')

        features = self.ds.drop('target', axis = 1)
        labels = self.ds['target']
        self.feature_names = features.columns.tolist()
        self.X = features.values
        self.y = labels.values

        # 2. DATA FILTERING - removing rows with missing values
        nan_mask = np.isnan(self.X).any(axis = 1)
        if nan_mask.sum() > 0:
            print(f'Warning: Dataset {self.dataset_name} contains {nan_mask.sum()} samples with NaN values. These samples will be removed.')
        self.X = self.X[~nan_mask]
        self.y = self.y[~nan_mask]

        # 3. GATHERING FEATURE TYPES
        self.feature_types = self._get_feature_types(self.X)

        # 4. LABEL ENCODING - both targets and features in case they are categorical (even though they most likely are already encoded in the PMLB repository, this is just to be sure)
        le = LabelEncoder()
        self.y = le.fit_transform(self.y)
        # Label encoding also all categorical features
        for i, ft in enumerate(self.feature_types):
            if ft == 'C':
                le_feat = LabelEncoder()
                self.X[:, i] = le_feat.fit_transform(self.X[:, i])
        
        # 5. DATASET NORMALISATION
        # Z-normalisation for the dataset
        if self.dataset_name not in self.configs.datasets_2d:
            if 'N' in self.feature_types:
                self.scaler = StandardScaler()
                # NOTE: Fitting the scaler only for the numerical features
                self.num_features_indices = [i for i, ft in enumerate(self.feature_types) if ft == 'N']
                self.scaler.fit(self.X[:, self.num_features_indices])
            else:
                self.scaler = None        
                self.num_features_indices = None
        else:
            self.scaler = None
            self.num_features_indices = None

        # 6. STRATIFIED K-FOLD SPLIT - for a fairer evaluation of different methods
        skf = StratifiedKFold(n_splits = kwargs.get('n_splits', 5), 
                              shuffle = True, 
                              random_state = self.configs.seed)
        self.train_idx, self.test_idx = [], []
        for train_index, test_index in skf.split(self.X, self.y):
            self.train_idx.append(train_index)
            self.test_idx.append(test_index)
        
        # 7. GENERATE A SOBOL-BASED SAMPLED DATASET THAT COVERS THE FEATURE SPACE (TO BE USED FOR EVALUATION PURPOSES)
        feature_bounds = np.vstack((np.min(self.X, axis = 0), np.max(self.X, axis = 0))).T
        rng = np.random.default_rng(self.configs.seed)
        n_samples = 500
        test_sobol_samples = Sobol(d = self.X.shape[1], scramble = 'scramble', optimization = None, rng = rng).random(n = n_samples)
        test_sobol_samples = scale(test_sobol_samples, feature_bounds[:, 0], feature_bounds[:, 1] + 1e-8)
        # while calculate_grid_coverage(points = test_sobol_samples, bounds = feature_bounds, grid = 25) < 0.10:
        #     initial_sobol_sample_number *= 2
        #     test_sobol_samples = Sobol(d = self.X.shape[1], scramble = 'scramble', optimization = None, rng = rng).random(n = initial_sobol_sample_number)
        #     test_sobol_samples = scale(test_sobol_samples, 1.1*feature_bounds[:, 0], 1.1*feature_bounds[:, 1])
        self.test_sobol_samples = test_sobol_samples

        # 8. STORING THE PRE_PROCESSED DATA
        if store_data:
            save_dir = os.path.join(self.configs.folders.data, self.dataset_name.lower())
            os.makedirs(save_dir, exist_ok = True)

            # 8.1. Original dataset
            np.savez_compressed(os.path.join(save_dir, 'data.npz'), features = self.X, labels = self.y)
            # 8.2. Train-test index splits
            np.savez_compressed(os.path.join(save_dir, 'train_splits.npz'), train_idx = np.array(self.train_idx, dtype = object))
            np.savez_compressed(os.path.join(save_dir, 'test_splits.npz'), test_idx = np.array(self.test_idx, dtype = object))      
            # 8.3. Sobol test set
            np.savez_compressed(os.path.join(save_dir, 'test_sobol_samples.npz'), test_sobol_samples = self.test_sobol_samples)
            # 8.4. Scaler (if applicable)
            if self.scaler is not None:
                joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.pkl'))   
            # 8.5. Additional relevant information
            info_dict = {
                'feature_names': self.feature_names,
                'feature_types': self.feature_types,
                'n_classes': len(np.unique(self.y)),
                'n_samples': self.X.shape[0],
                'scaler': True if self.scaler is not None else False
            }
            with open(os.path.join(save_dir, 'additional_info.yaml'), 'w') as file:
                yaml.dump(info_dict, file)


if __name__ == '__main__':

    configs = load_configs()
    for dataset_name in configs.datasets:
        print(f'Pre-processing dataset: {dataset_name}')
        pre_processor = PreProcess(dataset_name)
        pre_processor.pre_process()