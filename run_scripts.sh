#! /bin/bash

echo " ------- PRE-PROCESSING ------- "
python tests/pre_process.py

echo "\n------- OPTIMISATION ------- "
python tests/model_opt.py

echo "\n------- STUDY 1 ------- "
python tests/01_2D_dataset.py

echo "\n------- PARAMTERIC STUDY ON DS SIZES ------- "
python tests/02_parametric_synth_ds_tests.py

# echo "\n------- PERFORMANCE TESTS ------- "
# python tests/03_performance_tests.py

# echo "\n------- SHAP TESTS ------- "
# python tests/04_shap_tests.py

