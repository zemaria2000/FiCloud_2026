Just a brief summary of the results for the studied datasets. Note that here we have an additional 3 datasets, which are not in the original paper because they combine categorical and continuous, numerical variables.

This results folder is split into folders, each representing the results for a single dataset. Each dataset folder is organised as follows:

```
├── <dataset_name>/                   
├──── knn/ 
├────── fold_results.csv  # Individual fold results for the particular dataset+model(+DECODE) combination
├──── logreg/
├────── fold_results.csv 
├──── mlp/
├────── fold_results.csv 
├──── svm/
├────── fold_results.csv 
|
├──── avg_results.csv     # Average results for this specific dataset

```

The following table summarises the results for the datasets considered in the paper (considering the best baseline model per dataset).

| Dataset      | Typology         | MCC   | Fidelity | Jaccard |
|--------------|------------------|-------|----------|---------|
| ripley       | Baseline (mlp)   | 0.818 |          |         |
| ripley       | DECODE_mix       | 0.813 | 0.989    | 0.977   |
| ripley       | DECODE_orig      | 0.818 | 0.944    | 0.893   |
| ripley       | DECODE_synth     | 0.819 | 0.987    | 0.974   |
| banana       | DECODE_synth     | 0.749 | 0.942    | 0.888   |
| banana       | DECODE_orig      | 0.791 | 0.842    | 0.721   |
| banana       | DECODE_mix       | 0.773 | 0.941    | 0.886   |
| banana       | Baseline (mlp)   | 0.801 |          |         |
| prnn_synth   | DECODE_mix       | 0.763 | 0.987    | 0.974   |
| prnn_synth   | Baseline (mlp)   | 0.779 |          |         |
| prnn_synth   | DECODE_orig      | 0.709 | 0.941    | 0.882   |
| prnn_synth   | DECODE_synth     | 0.764 | 0.988    | 0.974   |
| iris         | DECODE_synth     | 0.922 | 0.916    | 0.829   |
| iris         | DECODE_orig      | 0.961 | 0.481    | 0.321   |
| iris         | DECODE_mix       | 0.903 | 0.917    | 0.830   |
| iris         | Baseline (logreg)| 0.970 |          |         |
| new_thyroid  | DECODE_mix       | 0.796 | 0.892    | 0.726   |
| new_thyroid  | Baseline (logreg)| 0.946 |          |         |
| new_thyroid  | DECODE_orig      | 0.871 | 0.622    | 0.371   |
| new_thyroid  | DECODE_synth     | 0.734 | 0.892    | 0.726   |
| phoneme      | Baseline (knn)   | 0.764 |          |         |
| phoneme      | DECODE_mix       | 0.544 | 0.837    | 0.686   |
| phoneme      | DECODE_orig      | 0.664 | 0.701    | 0.484   |
| phoneme      | DECODE_synth     | 0.358 | 0.833    | 0.681   |
| ecoli        | Baseline (logreg)| 0.850 |          |         |
| ecoli        | DECODE_mix       | 0.770 | 0.839    | 0.714   |
| ecoli        | DECODE_orig      | 0.806 | 0.549    | 0.373   |
| ecoli        | DECODE_synth     | 0.781 | 0.839    | 0.714   |