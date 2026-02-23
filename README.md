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