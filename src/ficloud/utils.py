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
    sobol_test_data = np.load(os.path.join(data_path, dataset_name.lower(), 'test_sobol_samples.npz'), allow_pickle=True)['test_sobol_samples']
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
        return trainX, trainY, testX, testY, sobol_test_data, scaler
    else:
        trainX, trainY, testX, testY = [], [], [], []
        for fold_idx in range(len(train_splits)):
            trainX.append(X[train_splits[fold_idx].astype(int)])
            trainY.append(y[train_splits[fold_idx].astype(int)])
            testX.append(X[test_splits[fold_idx].astype(int)])
            testY.append(y[test_splits[fold_idx].astype(int)])
        return trainX, trainY, testX, testY, sobol_test_data, scaler   
    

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


def calculate_xai_metrics(bb_model, surr_model, X, n_classes, scaler, num_feature_indices):
    """
        Function that will return adictionary containing 2 main metrics - Jaccard and Fidelity - that evaluate and compare the performance from the black-box and its surrogate model.
        Args:
            - bb_model: the black-box model object
            - surr_model: the surrogate model object
            - X (np.ndarray): the data features on which the predictions will be made
            - n_classes (int): number of classes in the classification task
            - scaler (StandardScaler or None): the scaler used for normalisation (if it exists)
            - num_feature_indices (int): numerical features to be scaled
        Returns:
            - metrics (dict): dictionary containing the calculated XAI metrics
    """
    if scaler is not None:
        scaled_X = X.copy()
        scaled_X[:, num_feature_indices] = scaler.transform(X[:, num_feature_indices])
        bb_preds = bb_model.predict(scaled_X)
    else:
        bb_preds = bb_model.predict(X)
    surr_preds = surr_model.predict(X)

    metrics = {
        'fidelity': fidelity_score(bb_preds, surr_preds),
        'jaccard': jaccard_similarity_global(bb_model, surr_model, X, n_classes, scaler = scaler, num_feature_indices = num_feature_indices)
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



####################################################################################
#################################### XAI METRICS ###################################
####################################################################################

def fidelity_score(bb_preds: np.ndarray, surrogate_preds: np.ndarray):
    """
        Function to calculate the fidelity score between the black-box model predictions and the surrogate model predictions. The fidelity score is defined as the accuracy between the two sets of predictions.
        Args:
            - bb_preds (np.ndarray): predictions of the black-box model
            - surrogate_preds (np.ndarray): predictions of the surrogate model
        Returns:
            - fidelity (float): fidelity score between the two sets of predictions
    """
    fidelity = np.sum(surrogate_preds == bb_preds)/len(bb_preds)

    return fidelity


def correctness_score(true_labels: np.ndarray, surrogate_preds: np.ndarray):
    """
        Function that computes the correctness score of a surrogate model, which is defined as the accuracy of the surrogate model predictions with respect to the true labels.
    """
    correctness = np.sum(surrogate_preds == true_labels)/len(true_labels)

    return correctness


def jaccard_similarity_neighbourhood(bb_model, surr_model,
                                    original_X: np.ndarray,
                                    original_probs: np.ndarray,
                                    n_classes: int,
                                    n_boundary_points: int = 20,
                                    n_neighbour_points: int = 20,
                                    sigma: float = 0.02,
                                    seed: int = 17):
    """
        Function that will help with the calculation of the Jaccard Similarity index between the decision boundaries of the black-box model and the surrogate model. The Jaccard Similarity index is defined as the size of the intersection of the two sets of predictions divided by the size of the union of the two sets of predictions. The two sets of predictions are obtained by generating a set of points in the neighbourhood of the decision boundary and then making predictions with both models on these points.
        Args:
            - bb_model: the black-box model object
            - surr_model: the surrogate model object
            - original_X (np.ndarray): the original data features (used to generate the neighbourhood)
            - original_probs (np.ndarray): the original data predicted probabilities (used to identify the points closest to the decision boundary). We assume that the probability scores are of shape (n_samples, n_classes)
            - n_classes (int): number of classes in the classification task
            - n_boundary_points (int): number of points to be generated in the neighbourhood of the decision boundary
            - n_neighbour_points (int): number of neighbour points to be generated for each boundary
            - sigma (float): standard deviation of the normal distribution used to generate the neighbour points
            - seed (int): random seed for reproducibility
    """

    # Step 1 - Choosing the "n_boundary_points" that are the closest to the decision boundary
    if n_classes == 2:
        dist_to_bound = np.abs(original_probs[:, 1] - 0.5)
        idx = np.argsort(dist_to_bound)[:n_boundary_points]
    else:
        # Retrieve the 2 highest probability scores for each point, and then the ones where the difference is the smallest will in theory be closer to the decision boundary
        part = np.partition(original_probs, -2, axis=1)  # last two are top2 (unordered)
        top2 = part[:, -2:]
        top1 = np.max(top2, axis=1)
        top2v = np.min(top2, axis=1)   
        diff_top2 = top1 - top2v
        idx = np.argsort(diff_top2)[:n_boundary_points]     
    boundary_X = original_X[idx]

    # Instantiating the Jaccard 
    overall_jaccard = np.zeros((n_neighbour_points, n_classes), dtype = float)
    neighbour_samples = []
    for i, x in enumerate(boundary_X):
        # Step 2 - For each boundary point, generate n_neighbour points in the neighbourhood
        x = x.reshape(1, -1)
        rng = np.random.default_rng(seed)
        sigma_arr = np.full(x.shape[1], sigma) if np.isscalar(sigma) else np.asarray(sigma)
        eps = rng.normal(0.0, sigma_arr, size=(x.shape[0], n_neighbour_points, x.shape[1]))
        X_neighbourhood = (x[:, None, :] + eps).reshape(x.shape[0] * n_neighbour_points, x.shape[1])
        neighbour_samples.append(X_neighbourhood)

        # Step 3 - conducting predictions to the new neighbourhood points with both the black-box model and the surrogate model
        bb_preds = bb_model.predict(X_neighbourhood)
        surr_preds = surr_model.predict(X_neighbourhood)

        # Step 4 - computing the Jaccard similarity index between the two sets of predictions
        for c in range(n_classes):
            A = (bb_preds == c)
            B = (surr_preds == c)
            union = np.logical_or(A, B).sum()
            if union == 0:
                overall_jaccard[i, c] = 1.0
            else:
                inter = np.logical_and(A, B).sum()
                overall_jaccard[i, c] = inter/union

    # Returning the average Jaccard similarity index across all boundary points and classes
    return np.mean(overall_jaccard), boundary_X, neighbour_samples


def jaccard_similarity_global(bb_model, surr_model, X: np.ndarray, n_classes: int, scaler = None, num_feature_indices = None):
    """
        Function to calculate the global Jaccard similarity index between the predictions of the black-box model and the surrogate model on a given dataset. The global Jaccard similarity index is defined as the size of the intersection of the two sets of predictions divided by the size of the union of the two sets of predictions.
        Args:
            - bb_model: the black-box model object
            - surr_model: the surrogate model object
            - X (np.ndarray): the data features on which the predictions will be made
            - n_classes (int): number of classes in the classification task
            - scaler (StandardScaler or None): the scaler used for normalisation (if it exists)
            - num_feature_indices (list of int or None): indices of the numerical features in X
    """ 
    if scaler is not None:
        scaled_X = X.copy()
        scaled_X[:, num_feature_indices] = scaler.transform(X[:, num_feature_indices])
        bb_preds = bb_model.predict(scaled_X)
    else:
        bb_preds = bb_model.predict(X)
    surr_preds = surr_model.predict(X)

    overall_jaccard = np.zeros(n_classes, dtype = float)
    for c in range(n_classes):
        A = (bb_preds == c)
        B = (surr_preds == c)
        union = np.logical_or(A, B).sum()
        if union == 0:
            overall_jaccard[c] = 1.0
        else:
            inter = np.logical_and(A, B).sum()
            overall_jaccard[c] = inter/union

    return np.mean(overall_jaccard)