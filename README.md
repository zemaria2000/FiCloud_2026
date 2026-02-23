# FiCloud_2026

## Repository structure

```
.
├── data/                     # Where the pre-processed datasets are stored
├── datasets/                 # Some datasets not included in the pmlb repository but used
├── figures/                  # Figures generated for analysis
├── optimisations/            # Outputs of optimisation processes
├── results/                  # Consolidated results (metrics, tables, etc.)
│   
├── src/   
├──── ficloud/            
├────── __init__.py        
├────── optimise.py           # optuna optimisation class
├────── pre_process.py        # pre-processing methodology
├────── test_models.py        # model tester class
├────── utils.py              # auxiliary functions
|
├── tests/
├──── 00_2D_dataset.py                  # Studies on a 2D dataset
├──── 01_pre_process.py                 # Pre-processing script
├──── 02_model_opt.py                   # Optimisation script
├──── 03_parametric_synth_ds_tests.py   # Study to assess dataset coverage vs. dataset size
├──── 04_performance_tests.py           # Performance tests for the optimised baseline models and DECODE
├──── 05_shap_tests.py                  # SHAP/feature importance tests and comparisons
|
├── .gitignore
├── configs.yaml              # general configs to the study
├── LICENSE
├── pyproject.toml 
├── README.md
├── requirements.txt
└── run_scripts.sh

```

## Installation

To install the library locally, please follow this simple steps

```bash
conda create -n ficloud python==3.10.6
conda activate ficloud
pip install .
pip install -r requirements.txt
pip install git+https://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@github.com/zemaria2000/decode.git@v1.5.0
```

## Running the scripts
All developed scripts are saved under the **tests** folder, and can be run through the run_scripts.sh script (only works on bash):

```bash
chmod +x run_scripts.sh
./run_scripts.sh
```

[!NOTE]
* DECODE's source code is not yet published. I have a personal access token so you can install it from my private repository 
* All datasets apart from Ripley are available through the [PMLB](https://epistasislab.github.io/pmlb/) repository 


## Different tests

* **00_2D_dataset.py**: focused around a very simple 2D dataset (Ripley dataset), this study focuses on visually proving the benefits of employing a synthetic dataset to train a surrogate model. For 4 different base models (SVM, KNN, LogReg and MLP), it (1) plots the decision boundary defined by each to separate class 0-1 samples, (2) it trains a DECODE model on the original dataset and plots its decision area, and (3) it trains a DECODE model on a series of different sized synthetic datasets to demontrate the evolution of the DECODE's decision area when compared to the one from the baseline model. Additionally, XAI metrics of Fidelity and Jaccard are extracted on an additional Sobol-sampled dataset to assess how the model and surrogate preds align when trained with different datasets.
* **01_pre_process.py**: just a pre-processing script focused on the datasets used in this study, which stores a 5-fold train-test cross validation split, and specific information regarding each dataset.
* **02_model_opt.py**: optimisation script, for the 4 baseline models, and for the 4 studied datasets as well. The best performing model parameters are stored and then used in subsequent tests.
* **03_parametric_synth_ds_tests.py**: this script tests different synthetic datasets generated for training, and assesses their coverage over the entire domain of our original dataset. These are also compared with the original dataset's coverage. It serves to analyse the synthetic dataset size that is required for us to be able to have a significant coverage over the entire domain of our dataset, to then train a surrogate model that reflects the model's behaviour over the entire domain.
* **04_performance_tests.py**: script which will analyse the performance, for each dataset, of 4 different "model" instances: (1) the baseline model with optimised parameters, (2) a DECODE model trained only on the original dataset, (3) a DECODE model trained only on a synthetic dataset (dimensions to be optimised based on the results of 03 tests), and (4) a DECODE model trained on a combination of original and synthetic samples. Evaluation is conducted for the 5 test folds (thereby requiring also 5 train instances, 5 DECODE models, and 5 synthetic datasets), and also for a sobol-sampled dataset, once again to analyse the discrepancies in the Jaccard and Fidelity metrics.
* **05_shap_tests.py**: final script, where a baseline model is trained and SHAP is used to assess the feature importances for the global original dataset and the sobol-sampled one. Then, the previously trained 3 DECODE instances (original data, synthetic data, and mix) will also be analysed in terms of feature importance, and further analysis will be conducted.