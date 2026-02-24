"""
    Class for model optimisations using optuna
"""

import numpy as np
import os
import pandas as pd
from datetime import datetime
import yaml
from munch import Munch
from sklearn import metrics
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from .utils import load_base_model, make_serializable, load_configs, load_dataset
from pathlib import Path
from copy import deepcopy

import warnings
warnings.filterwarnings("ignore", module="sklearn")


# Early stopping callback for optuna studies
class EarlyStoppingCallback:
    def __init__(self, patience: int = 20):
        self.patience = patience
        self.best_value = None
        self.counter = 0

    def __call__(self, study, trial):
        current_best = study.best_value

        # First trial initializes best_value
        if self.best_value is None:
            self.best_value = current_best
            return

        # If improvement -> reset counter
        if study.direction == optuna.study.StudyDirection.MINIMIZE:
            improved = current_best < self.best_value
        else:
            improved = current_best > self.best_value

        if improved:
            self.best_value = current_best
            self.counter = 0
        else:
            self.counter += 1

        # Stop if no improvement for "patience" trials
        if self.counter >= self.patience:
            print(f"Early stopping: no improvement in {self.patience} consecutive trials.")
            study.stop()


class OptimiseModel:

    def __init__(self, 
                 model_name: str,
                 dataset_name: str,
                 obj_function: str = None,
                 opt_direction: str = 'maximize',
                 **kwargs):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - dataset_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics 
                - opt_direction (str): the direction for optimisation. Depending on the metric, we should be careful in defining it (minimize vs maximize)
                - kwargs: additional kwargs for specific functions (namely for the obj_function)
        """
        self.model_name = model_name.lower()
        self.dataset_name = dataset_name.lower()
        self.opt_direction = opt_direction
        self.kwargs = kwargs
        self.configs = load_configs()
        # Loading the additional information regarding the specific dataset
        with open(os.path.join(self.configs.folders.data, dataset_name.lower(), 'additional_info.yaml'), 'r') as f:
            dataset_info = yaml.safe_load(f)
        self.dataset_info = Munch.fromDict(dataset_info)
        
        # Load the dataset that was already pre-processed (we only want the train set of data!)
        data_folder = os.path.join(self.configs.folders.data, self.dataset_name)
        if not os.path.exists(data_folder):
            raise FileNotFoundError(f"Dataset folder {data_folder} does not exist! Please check the dataset name provided...")
        
        # Loading data
        # NOTE: For the optimisation process, I'll be only using 3 splits from k-fold - the 3 first ones
        trainX, trainY, testX, testY, _, self.scaler = load_dataset(self.dataset_name)
        self.optX, self.optY, self.valX, self.valY = trainX[:3], trainY[:3], testX[:3], testY[:3]

        # Extracting info on the feature types + numerical feature indexes
        self.num_feature_indices = [i for i, ft in enumerate(self.dataset_info.feature_types) if ft == 'N']

        # Pre-scaling the data if a scaler is available
        if self.scaler is not None:
            for i in range(len(self.optX)):
                self.optX[i][:, self.num_feature_indices] = self.scaler.transform(self.optX[i][:, self.num_feature_indices])
            for i in range(len(self.valX)):
                self.valX[i][:, self.num_feature_indices] = self.scaler.transform(self.valX[i][:, self.num_feature_indices])

        # Obtain the objective function, that should be compatible to sklearn
        if obj_function is not None:
            self.obj_function_name = obj_function.strip().lower().replace(" ", "_") # NOTE: Check the compatible name in https://scikit-learn.org/stable/modules/model_evaluation.html
        else:
            self.obj_function_name = 'matthews_corrcoef'
        self.obj_function = getattr(metrics, self.obj_function_name)

    ##########################################################################
    ############ FUNCTIONS TO GENERATE HYPERPARAMS FOR EACH MODEL ############
    ##########################################################################

    def generate_hyperparams(self, trial):
        """ 
            Function that for each trial will generate the hyperparams, depending on the specific model being assessed
            Returns:
                - hyperparams (dict): dictionary with the new tree hyperparams to be tested
        """
        if self.model_name == 'logreg':
            return self._generate_hyperparams_logreg(trial)      
        elif self.model_name == 'svm':
            return self._generate_hyperparams_svm(trial)  
        elif self.model_name == 'knn':
            return self._generate_hyperparams_knn(trial)  
        elif self.model_name == 'mlp':
            return self._generate_hyperparams_mlp(trial)  

    def _generate_hyperparams_logreg(self, trial):
        # NOTE: there are some conditional hyperparameters that depend on others - https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
        # Solver conditional search space - possible error! - https://github.com/optuna/optuna/issues/2564
        if len(np.unique(self.optY[0])) > 2:   # liblinear solver is not compatible
            solver_aux = trial.suggest_categorical('solver_aux_1', ['lbfgs', 'newton-cg', 'newton-cholesky', 'sag', 'saga'])
        else:
            solver_aux = trial.suggest_categorical('solver_aux_2', ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga'])
        solver = solver_aux
        trial.set_user_attr('solver', solver)
        # Penalty based on the solver that was chosen
        if solver in ['lbfgs', 'newton-cg', 'newton-cholesky', 'sag']:
            penalty_aux = trial.suggest_categorical('penalty_aux_1', ['l2', None])
        elif solver == 'liblinear':
            penalty_aux = trial.suggest_categorical('penalty_aux_2', ['l1', 'l2'])
        elif solver == 'saga':
            penalty_aux = trial.suggest_categorical('penalty_aux_3', ['l1', 'l2', 'elasticnet', None])
        penalty = penalty_aux
        trial.set_user_attr('penalty', penalty)
        if penalty == 'elasticnet':
            l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
        else:
            l1_ratio = None
            trial.set_user_attr('l1_ratio', l1_ratio)
        # Remaining hyperparameters
        c = trial.suggest_float('C', 1e-3, 10, log = True)
        max_iter = trial.suggest_categorical('max_iter', [100, 200, 500])
        class_weight = 'balanced'
        trial.set_user_attr('class_weight', class_weight)
        hyperparams = {
            'solver': solver,
            'penalty': penalty,
            'C': c,
            'max_iter': max_iter,
            'random_state': self.configs.seed,
            'l1_ratio': l1_ratio,
            'class_weight': class_weight
        }
        return hyperparams

    def _generate_hyperparams_svm(self, trial):
        c = trial.suggest_float('C', 1e-3, 10, log = True)
        kernel = trial.suggest_categorical('kernel', ['linear', 'poly', 'rbf', 'sigmoid'])
        # Conditional hyperparameters
        if kernel == 'poly':
            degree = trial.suggest_int('degree', 2, 3)
        else:
            degree = 3
            trial.set_user_attr('degree', degree)
        if kernel in ['rbf', 'sigmoid']:
            gamma = trial.suggest_float('gamma', 1e-4, 1e-1, log = True)
        else:
            gamma = 'auto'
            trial.set_user_attr('gamma', gamma)
        class_weight = 'balanced'
        trial.set_user_attr('class_weight', class_weight)
        hyperparams = {
            'C': c,
            'kernel': kernel,
            'degree': degree,
            'gamma': gamma,
            'class_weight': class_weight,
            'random_state': self.configs.seed
        }
        return hyperparams

    def _generate_hyperparams_knn(self, trial):
        n_neighbors = trial.suggest_int('n_neighbors', 2, 20)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        metric = trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski'])
        algorithm = trial.suggest_categorical('algorithm', ['auto', 'ball_tree', 'kd_tree', 'brute'])
        hyperparams = {
            'n_neighbors': n_neighbors,
            'weights': weights,
            'algorithm': algorithm,
            'metric': metric
        }
        return hyperparams

    def _generate_hyperparams_mlp(self, trial):
        # NOTE: need to use some auxiliary hyperparameters to define the hidden layer sizes
        hidden_layer_size = trial.suggest_int('hidden_layer_size_aux', 8, 32)
        hidden_layer_sizes = (hidden_layer_size, )
        trial.set_user_attr('hidden_layer_sizes', hidden_layer_sizes)
        # Remaining hyperparameters
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
        activation = trial.suggest_categorical('activation', ['relu', 'tanh', 'logistic'])
        solver = trial.suggest_categorical('solver', ['adam', 'sgd', 'lbfgs'])
        alpha = trial.suggest_float('alpha', 1e-5, 1e-1, log = True)
        learning_rate = 'constant'
        trial.set_user_attr('learning_rate', learning_rate)
        if solver in ['adam', 'sgd']:
            learning_rate_init = trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log = True)
        else:
            learning_rate_init = 0.001
            trial.set_user_attr('learning_rate_init', learning_rate_init)
        max_iter = trial.suggest_categorical('max_iter', [50, 100, 200])
        early_stopping = True
        n_iter_no_change = 10
        trial.set_user_attr('early_stopping', early_stopping)
        trial.set_user_attr('n_iter_no_change', n_iter_no_change)
        hyperparams = {
            'hidden_layer_sizes': hidden_layer_sizes,
            'activation': activation,
            'solver': solver,
            'alpha': alpha,
            'learning_rate': learning_rate,
            'learning_rate_init': learning_rate_init,
            'max_iter': max_iter,
            'random_state': self.configs.seed,
            'batch_size': batch_size,
            'early_stopping': early_stopping,
            'n_iter_no_change': n_iter_no_change
        }
        return hyperparams


    ##########################################################################
    #################### REMAINING OPTIMISATION FUNCTIONS ####################
    ##########################################################################

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        hyperparams = self.generate_hyperparams(trial)
        fold_scores = []
        base_model = load_base_model(self.model_name).set_params(**hyperparams)
        for fold_idx, (trainX, trainY, testX, testY) in enumerate(zip(self.optX, self.optY, self.valX, self.valY)):
            # Fitting the model with the current hyperparams
            try:
                default_model = deepcopy(base_model)
                default_model.fit(trainX, trainY)
                val_preds = default_model.predict(testX)
                fold_scores.append(self.obj_function(testY, val_preds, **self.kwargs))
                # Reporting the scores
                trial.report(np.mean(fold_scores), step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()
                del default_model
            except optuna.TrialPruned:
                del default_model
                raise
            except Exception as e:
                trial.set_user_attr("error", str(e))
                del default_model
                return -1e-8 if self.opt_direction == "maximize" else 1e8

        return np.mean(fold_scores)
        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(direction = self.opt_direction, 
                                         sampler = optuna.samplers.TPESampler(seed = self.configs.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 20, n_warmup_steps = 1, interval_steps = 5),
                                         load_if_exists = False)
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', 200),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = 20)])


    def store_opt_results(self, opt_name: str = None, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        df = pd.DataFrame()
        # Other important params
        other_params = {'obj_function': self.obj_function_name, 'opt_direction': self.opt_direction}
        for i, trial in enumerate(self.study.trials):
            df = pd.concat([df, pd.concat([pd.DataFrame(trial.params, index = [i]), pd.DataFrame([trial.user_attrs], index = [i]), pd.DataFrame(other_params, index = [i]), pd.DataFrame({'test_score': trial.value}, index = [i])], axis = 1)], axis = 0)
        cols_to_delete = [col for col in df.columns if 'aux' in col]
        df.drop(columns = cols_to_delete, inplace = True)
        df = df.sort_values(by = 'test_score', ascending = False if self.opt_direction == 'maximize' else True)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, self.dataset_name, opt_name if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Building a plot also with optimisation history
        fig = optuna.visualization.plot_optimization_history(self.study)
        fig.write_image(os.path.join(target_folder_name, 'opt_history.pdf'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.model_name = self.model_name
            store_hyperparams.dataset_name = self.dataset_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)
            store_hyperparams.opt_metric = str(self.obj_function_name)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            params_keys = self.study.best_trial.params.keys()
            study_best_params = self.study.best_trial.params 
            for key in list(params_keys):
                if 'aux' in key:
                    del study_best_params[key]
            # Adding user attributes
            user_attrs = self.study.best_trial.user_attrs
            # del user_attrs['train_score']
            study_best_params.update(user_attrs)
            store_hyperparams.hyperparams = Munch(study_best_params)   
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']         
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)



if __name__ == '__main__':

    configs = load_configs()
    for dataset_name in configs.datasets:
        for model_name in configs.baseline_models:
            print(f'Optimising model: {model_name} on dataset: {dataset_name}')
            optimiser = OptimiseModel(model_name = model_name, dataset_name = dataset_name)
            optimiser.run_optimisation(n_trials = configs.opt_runs)
            optimiser.store_opt_results(opt_name = f'{model_name}', store_params = True)