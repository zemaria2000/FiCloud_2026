"""
    Script for pre-processing the datasets
"""

import yaml
from munch import Munch
from ficloud.pre_process import PreProcess

with open('configs.yaml', 'r') as f:
    configs = yaml.safe_load(f)
    configs = Munch.fromDict(configs)


if __name__ == '__main__':
    
    for dataset_name in configs.datasets:
        print(f'Pre-processing dataset: {dataset_name}')
        pre_processor = PreProcess(dataset_name)
        pre_processor.pre_process()