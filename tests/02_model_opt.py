"""
    Script dedicated to conducting optimisation tests for the baseline models.
"""

import yaml
from munch import Munch
from ficloud.optimise import OptimiseModel

with open('configs.yaml', 'r') as f:
    configs = yaml.safe_load(f)
    configs = Munch.fromDict(configs)

OPT_RUNS = 500
if __name__ == '__main__':

    for dataset_name in configs.datasets:
        for model_name in configs.baseline_models:
            print()
            print(f'Optimising model: {model_name} on dataset: {dataset_name}')
            print()
            optimiser = OptimiseModel(model_name = model_name, dataset_name = dataset_name)
            optimiser.run_optimisation(n_trials = OPT_RUNS)
            optimiser.store_opt_results(opt_name = f'{model_name}', store_params = True)