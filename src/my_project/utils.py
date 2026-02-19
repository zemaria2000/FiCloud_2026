import numpy as np
import yaml
from pathlib import Path
from munch import Munch
import os
import joblib

# All baseline models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# Sklearn metrics
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef   


def load_configs():
    """
        Loading the configurations from the configs.yaml file and returning them as a Munch object for easy access.
    """

    project_root = Path(__file__).resolve().parent.parent.parent
    config_path = project_root / 'configs.yaml'
    with open(config_path, 'r') as file:
        configs = Munch.fromDict(yaml.safe_load(file))
    
    # Automatically creating the folders if they do not exist
    for folder in configs.folders.values():
        folder_path = project_root / folder
        if not folder_path.exists():
            folder_path.mkdir(parents = True, exist_ok = True)
    
    return configs


def load_dataset(dataset_name: str, use_folds: bool = True):
    """
        Function to load a spaecific dataset base on its name
        Args:
            - dataset_name (str): name of the dataset to be loaded
            - use_folds (bool): whether to load the train/test folds for the dataset (if they exist)
        Returns:
            - trainX (np.ndarray): training features
            - trainY (np.ndarray): training labels
            - testX (np.ndarray): test features
            - testY (np.ndarray): test labels
            - scaler (StandardScaler or None): the scaler used for normalisation (if it exists)
    """ 

    configs = load_configs()
    data_path = configs.folders.data
     
    # Load data + scaler
    data = np.load(os.path.join(data_path, dataset_name.lower(), 'data.npz'))
    train_splits = np.load(os.path.join(data_path, dataset_name.lower(), "train_splits.npz"), allow_pickle=True)['train_idx']
    test_splits = np.load(os.path.join(data_path, dataset_name.lower(), "test_splits.npz"), allow_pickle=True)['test_idx']
    try:
        scaler = joblib.load(os.path.join(data_path, dataset_name.lower(), 'scaler.pkl'))
    except FileNotFoundError:
        scaler = None
    X, y = data['features'], data['labels']
    if not use_folds:
        trainX, trainY = X[train_splits[0].astype(int)], y[train_splits[0].astype(int)]
        testX, testY = X[test_splits[0].astype(int)], y[test_splits[0].astype(int)]
        return trainX, trainY, testX, testY, scaler
    else:
        trainX, trainY, testX, testY = [], [], [], []
        for fold_idx in range(len(train_splits)):
            trainX.append(X[train_splits[fold_idx].astype(int)])
            trainY.append(y[train_splits[fold_idx].astype(int)])
            testX.append(X[test_splits[fold_idx].astype(int)])
            testY.append(y[test_splits[fold_idx].astype(int)])
        return trainX, trainY, testX, testY, scaler   
    

def load_base_model(model_name: str):
    """
        Auxiliary function that will load a baseline model based on its name
        Args:
            - model_name (str): name of the baseline model to be loaded
        Returns:
            - model: sklearn model object
    """

    configs = load_configs()

    baseline_models = configs.baseline_models
    if model_name.lower() not in baseline_models:
        raise ValueError(f"Model {model_name} is not supported. Supported models: {baseline_models}")
    else:
        if model_name.lower() == 'logreg':
            return LogisticRegression(random_state = configs.seed, verbose = 0)
        elif model_name.lower() == 'svm':
            return SVC(random_state = configs.seed, verbose = False, probability = True)
        elif model_name.lower() == 'knn':
            return KNeighborsClassifier()
        elif model_name.lower() == 'mlp':
            return MLPClassifier(random_state = configs.seed, verbose = 0) 
        

def retrieve_optimised_params(model_name: str, dataset_name: str):
    """
        Function to retrieve the optimised hyperparameters for a given model + dataset combination. Note that they are stored under the "optimisations/dataset_name/model_name" folder.
        Args:
            - model_name (str): name of the baseline model
            - dataset_name (str): name of the dataset
    """
    configs = load_configs()
    opt_path = os.path.join(configs.folders.optimisations, dataset_name.lower(), model_name)
    
    with open(os.path.join(opt_path, 'hyperparams.yaml'), 'r') as f:
        return yaml.safe_load(f)['hyperparams']


def calculate_performance_metrics(true_labels, predictions):
    """
        Function to calculate various performance metrics given true labels and model predictions.
        Args:
            - true_labels (array-like): true labels of the test set
            - predictions (array-like): model predictions on the test set
        Returns:
            - metrics (dict): dictionary containing various performance metrics
    """
    metrics = {
        'accuracy': accuracy_score(true_labels, predictions),
        'f1_score': f1_score(true_labels, predictions, average = 'weighted'),
        'precision': precision_score(true_labels, predictions, average = 'weighted'),
        'recall': recall_score(true_labels, predictions, average = 'weighted'),
        'mcc': matthews_corrcoef(true_labels, predictions),
    }
    return metrics


# Auxiliary function to store numpy objects in a yaml
def make_serializable(obj):
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_serializable(v) for v in obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj