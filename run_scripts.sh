#! /bin/bash

echo " ------- PRE-PROCESSING ------- "
python src/ficloud/pre_process.py

echo "\n------- STUDY 1 ------- "
python tests/00_2D_dataset.py

echo "\n------- PRE-PROCESS ------- "
python tests/01_parametric_synth_ds_tests.py

echo "\n------- OPTIMISATION ------- "
python tests/02_model_opt.py

echo "\n------- PARAMTERIC STUDY ON DS SIZES ------- "
python tests/03_parametric_synth_ds_tests.py

echo "\n------- PERFORMANCE TESTS ------- "
python tests/04_performance_tests.py

echo "\n------- SHAP TESTS ------- "
python tests/05_shap_tests.py

