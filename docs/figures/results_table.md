| Experiment | Test macro-F1 | Test accuracy | Val macro-F1 | Splits won vs. RF | Parameters |
|---|---:|---:|---:|---:|---:|
| 00_random_forest | **79.9** ± 6.6 | 80.0 ± 6.0 | 83.7 | – | – |
| 01_cnn_baseline | **58.6** ± 4.2 | 60.0 ± 4.5 | 67.9 | 0/5 | 54541 |
| 02_cnn_augmented | **59.2** ± 4.9 | 61.0 ± 5.3 | 67.3 | 0/5 | 54541 |
| 03_tcn_augmented | **63.1** ± 6.2 | 65.7 ± 3.8 | 68.0 | 0/5 | 98189 |
| 04_gru_augmented | **63.6** ± 6.5 | 66.3 ± 5.4 | 73.0 | 0/5 | 117773 |
| 05_two_branch_augmented | **60.4** ± 2.8 | 61.5 ± 3.3 | 67.4 | 0/5 | 100301 |
| 06_statistics_fusion_tcn | **59.5** ± 3.5 | 61.7 ± 4.0 | 69.1 | 0/5 | 114650 |
| 07_tcn_gripper | **74.6** ± 3.4 | 75.3 ± 4.6 | 84.7 | 1/5 | 89229 |
| 08_tcn_gripper_wrench | **77.1** ± 5.3 | 77.0 ± 5.0 | 84.5 | 1/5 | 90765 |
| 09_gru_gripper_wrench | **79.7** ± 4.5 | 80.0 ± 5.0 | 86.2 | 2/5 | 106637 |
| 10_tcn_gripper_wrench_ensemble | **77.5** ± 2.5 | 78.4 ± 2.1 | 82.9 | 1/5 | 453825 |
| 11_gru_gripper_wrench_ensemble | **81.1** ± 3.9 | 81.4 ± 4.4 | 85.8 | 3/5 | 533185 |
