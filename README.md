# DECODE: DEcision tree Capturing Opaque DEcisions via Coverage-Driven Synthetic Sampling

DECODE constitues a tree-based surrogate model that focuses mostly on providing truthful explanations of Machine Learning black-box models. To do so, we introduce DECODE in combination with an **Empty Space Search** approach for synthetic dataset generation, which generates synthetic samples across a dataset's domain to ensure our explanations are not influenced by any potential training data bias that exists in our original data.   
The goal here, once again, is **prioritising model explainability/interpretability rather than raw performance**, focusing especially on corner/rare cases where few to none original samples are available, yet with the model generating potential unrealistic decision boundaries in those zones.   

## Base methodology

Overall, DECODE is summarised by the following picture:

<div style="background-color: white; display: inline-block; padding: 15px;">
  <img src="pics/methodology.png" alt="Methodology">
</div>   
<p></p>

It consists on the following steps:
1. **Selecting the train dataset**
2. **Fitting a black-box model**: choosing a black-box model to train on our original labelled dataset, and to generate our red decision boundary.
3. **ESS sampling of a new dataset**: after sampling a group of points from our original dataset, our goal is to **generate a synthetic and labelled dataset**, focused on data distribution across the domain. To do so, we:
    - 3.1. Randomly choose a set of original points as the baseline for ESS
    - 3.2. Deploy ESS, whose focus is to maximise the distances between the nackground points and the new points, creating the most diverse dataset possible
    - 3.3. Use the trained black-box model to label our new points (once again, a non-perfect model will make mistakes, but the goal is to explain, through an interpretable tree representation, those exact errors)
4. **Build the surrogate model**: using the syntehtic dataset + the predictions from the black-box model, a tree-based surrogate will be built.

## Mathematical explanation 

t.b.d

## Main results

### 2D dataset comparison

This initial study focused on the banana 2D dataset, and showcases the results for the MLP model and its DECODE representations. The first column showacses a surrogate tree-based representation trained with original data, with the second column leveraging syntehtic dataset. The pictures clearly outline the advantages of combining ESS-based synthetic dataset sampling with a tree-based representation.

<table>
  <tr>
    <td align="center">
      <img src="pics/original.png" width="500" alt="file1"><br>
      Original dataset + boundaries
    </td>
    <td align="center">
      <img src="pics/synth.png" width="500" alt="file2"><br>
      Synthetic dataset
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="pics/decode_orig.png" width="500" alt="file3"><br>
      DECODE trained with original dataset
    </td>
    <td align="center">
      <img src="pics/decode_synth.png" width="500" alt="file4"><br>
      DECODE trained with synthetic dataset
    </td>
  </tr>
</table>

Main findings:
* Using the original dataset, the surrogate model is **largely affected by training data bias**, with rules focusing on the high-density regions (inside the dataset)
* Using the synthetic dataset, however it can be clearly seen that the rules are balanced across the entire dataset, and cover both high-density and low-density regions similarly.
* Explanations for DECODE trained with synthetic data are much better that those for the original data, much because the **synthetic dataset eliminates original train data bias, and DECODE treats every single point equally when building the tree representation.


### MCC and fidelity comparisons

Across the datasets, different model variations were compared regarding performance - MCC - and explainability - fidelity and Jaccard (metric definition can be found in the paper). The baseline models were compared to 3 DECODE variations: (1) DECODE_orig, using the original train data, (2) DECODE_synth, using the synthetic dataset sampled through ESS, and (3) DECODE_mix using a mix of both datasets. Moreover, fidelity and Jaccard metrics were computed on a Sobol sampled dataset, that spanned across the entire dataset to ensure a fair comparison of model explainability indicators.

<table align="center" width="100%">
  <tr>
    <td align="center">
      <img src="pics/mcc_comparison.png" width="50%" alt="MCC"><br>
      MCC
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="pics/fidelity_comparison.png" width="50%" alt="Fidelity"><br>
      Fidelity
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="pics/jaccard_comparison.png" width="50%" alt="Jaccard"><br>
      Jaccard
    </td>
  </tr>
</table>

Main findings:
* As expected, and because all models are tested on the original test set for MCC (with the natural data bias), DECODE_orig performs overall better than the other synthetic variations. That is because the DECODE_orig tree was built with data that was naturally biased to high populated regions
* However, when looking at fidelity and Jaccard metrics, it is clear that DECODE trained with synthetic data is much better, more than double in some instances. This **model fidelity** is extremely important in terms of interpretability and explainability, and it better reflects how the surrogate aligns with the baseline model across the entire dataset range.

### SHAP/feature importance alignment

Final comparison assessed how SHAP feature importances, applied to the baseline methods (logreg, svm, knn, mlp) aligned with fegature importances from the DECODE representations. Here, we assess importances **on the Sobol-sampled dataset** for the baselilne model, against the importances from each DECODE variation computed based on how features appear and reduce impurity in the tree itself.

<table align="center" width="100%" cellspacing="20">
  <tr>
    <td align="center">
      <img src="pics/logreg_shap_heatmap.png" width="80%" alt="MCC"><br>
      Logistic Regression
    </td>
    <td align="center">
      <img src="pics/svm_shap_heatmap.png" width="80%" alt="MCC"><br>
      SVM
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="pics/knn_shap_heatmap.png" width="80%" alt="Fidelity"><br>
      KNN
    </td>
    <td align="center">
      <img src="pics/mlp_shap_heatmap.png" width="80%" alt="Jaccard"><br>
      MLP
    </td>
  </tr>
</table>

Main findings:
* DECODE_orig clearly has the lowest correlation values, on average for all datasets, compared with the other studied models/variations.
* This indicates that indeed, a DECODE model trained only on original data does not fully align with its baseline representation, and does not fully rely on the same features the baseline does. Once again, that is largely due to how high density areas of data influence the way of the tree to decide splits.
* On the other hand, DECODE variations trained with syntehtic data almost perfectly align, in terms of feature importances, with their baseline model. They benefit from data sampling in low density zones, which helps the DECODE model to better decifer boundary areas and create rules for those

### Overall conclusions

* Surrogate representations of black-box models largely depend on the data that is used.
* Original data distribution bias crucially influences these surrogate representations.
* Explanation of rare and corner cases, many times the most critical, requires a surrogate representation with high fidelity, even if it performs slightly worse in data reflecting typical conditions.
* Synthetic dataset generation through ESS proves critical to ensure a good surrogate representation.
* Better surrogate MCC performance does not directly translate to better baseline explainability. 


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
├──── pre_process.py                    # Pre-processing script
├──── model_opt.py                      # Optimisation script
├──── 01_2D_dataset.py                  # Studies on 2D datasets
├──── 02_parametric_synth_ds_tests.py   # Study to assess dataset coverage vs. dataset size
├──── 03_performance_tests.py           # Performance tests for the optimised baseline models and DECODE
├──── 04_shap_tests.py                  # SHAP/feature importance tests and comparisons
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
conda create -n ficloud python==3.10.16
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

* **pre_process.py**: just a pre-processing script focused on the datasets used in this study, which stores a 5-fold train-test cross validation split, and specific information regarding each dataset.
* **model_opt.py**: optimisation script, for the 4 baseline models, and for the studied datasets as well. The best performing model parameters are stored and then used in subsequent tests.
* **01_2D_dataset.py**: focused around simple 2D datasets, this study focuses on visually proving the benefits of employing a synthetic dataset to train a surrogate model. For 4 different base models (SVM, KNN, LogReg and MLP), it (1) plots the decision boundary defined by each to separate class 0-1 samples, (2) it trains a DECODE model on the original dataset and plots its decision area, and (3) it trains a DECODE model on a series of different sized synthetic datasets to demontrate the evolution of the DECODE's decision area when compared to the one from the baseline model. Additionally, XAI metrics of Fidelity and Jaccard are extracted on an additional Sobol-sampled dataset to assess how the model and surrogate preds align when trained with different datasets.
* **02_parametric_synth_ds_tests.py**: this script tests different synthetic datasets generated for training, and assesses their coverage over the entire domain of our original dataset. These are also compared with the original dataset's coverage. It serves to analyse the synthetic dataset size that is required for us to be able to have a significant coverage over the entire domain of our dataset, to then train a surrogate model that reflects the model's behaviour over the entire domain.
* **03_performance_tests.py**: script which will analyse the performance, for each dataset, of 4 different "model" instances: (1) the baseline model with optimised parameters, (2) a DECODE model trained only on the original dataset, (3) a DECODE model trained only on a synthetic dataset (dimensions to be optimised based on the results of 03 tests), and (4) a DECODE model trained on a combination of original and synthetic samples. Evaluation is conducted for the 5 test folds (thereby requiring also 5 train instances, 5 DECODE models, and 5 synthetic datasets), and also for a sobol-sampled dataset, once again to analyse the discrepancies in the Jaccard and Fidelity metrics.
* **04_shap_tests.py**: final script, where a baseline model is trained and SHAP is used to assess the feature importances for the global original dataset and the sobol-sampled one. Then, the previously trained 3 DECODE instances (original data, synthetic data, and mix) will also be analysed in terms of feature importance, and further analysis will be conducted.