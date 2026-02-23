#! /bin/bash

echo " ------- PRE-PROCESSING ------- "
python src/ficloud/pre_process.py

echo "\n------- STUDY 1 ------- "
python 01_2D_dataset.py

echo "\n------- STUDY 2 ------- "
python 02_parametric_synth_ds_tests.py

echo "\n------- STUDY 3 ------- "
python 03_performance_tests.py