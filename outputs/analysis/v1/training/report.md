# Sklearn feature-model results (data version v1)

192 runs: 4 splits, 6 feature sets, 
8 models. Runs are ranked by `test_auc` 
(higher is better) 
and tables show each split's top 10; every run is in `summary.csv`.

Each run grid-searches one model on one feature set with cross-validation over the training datasets, 
then is scored on test datasets that were held out of training entirely.

- `best_cv_auc`: cross-validated AUC on the training datasets (the score used to pick hyperparameters).
- `cv_test_drop`: `best_cv_auc` minus `test_auc`.
- `threshold_gain`: balanced accuracy at the best possible threshold on the test set, minus balanced 
accuracy at the model's default threshold. The threshold is tuned on the test data itself, so this is 
an upper bound on what recalibrating could give.

## Cross-validation vs held-out datasets

Medians over each split's runs.

| split | runs | median_cv_auc | median_test_auc | median_cv_test_drop | best_test_auc | median_threshold_gain |
|---|---|---|---|---|---|---|
| fma_sonics | 48 | 0.8999 | 0.8244 | 0.0513 | 0.9946 | 0.0588 |
| jamendo_to_sleepyjesse | 48 | 0.9333 | 0.7086 | 0.1755 | 0.8755 | 0.0580 |
| sleepyjesse | 48 | 0.9620 | 0.6743 | 0.2839 | 0.8599 | 0.0628 |
| train_big_test_rest | 48 | 0.9997 | 0.5230 | 0.4701 | 0.5945 | 0.0109 |

![Cross-validation vs held-out AUC](cv_vs_test.png)

## `test_auc` across splits

Splits differ in both their training and test datasets (listed below), so columns are not the same task. `spread` is the best split minus the worst. Top 10 combinations by mean; all are in `split_comparison.csv`.

| feature_set | model | fma_sonics | jamendo_to_sleepyjesse | sleepyjesse | train_big_test_rest | mean | spread |
|---|---|---|---|---|---|---|---|
| all | hist_gradient_boosting | 0.9432 | 0.8755 | 0.8599 | 0.5236 | 0.8005 | 0.4196 |
| spectral_shape | hist_gradient_boosting | 0.9406 | 0.8457 | 0.8211 | 0.5326 | 0.7850 | 0.4080 |
| no_rms | hist_gradient_boosting | 0.9371 | 0.8457 | 0.8221 | 0.5002 | 0.7763 | 0.4370 |
| contrast_only | hist_gradient_boosting | 0.9466 | 0.7743 | 0.8201 | 0.5558 | 0.7742 | 0.3908 |
| all | random_forest | 0.9236 | 0.8378 | 0.8099 | 0.5250 | 0.7741 | 0.3986 |
| all | extra_trees | 0.9294 | 0.8390 | 0.8012 | 0.5232 | 0.7732 | 0.4063 |
| contrast_only | extra_trees | 0.9703 | 0.7784 | 0.7724 | 0.5306 | 0.7629 | 0.4397 |
| no_rms | extra_trees | 0.9447 | 0.8204 | 0.7559 | 0.5229 | 0.7610 | 0.4219 |
| contrast_only | random_forest | 0.9348 | 0.7806 | 0.7774 | 0.5361 | 0.7572 | 0.3987 |
| spectral_shape | extra_trees | 0.9335 | 0.8162 | 0.7559 | 0.5231 | 0.7572 | 0.4104 |

![test_auc by model and feature set](heatmap_by_split.png)

## fma_sonics

train: aime, haim, jamendo_max_caps, sleepyjesse (61,498 tracks)  |  test: free_music_archive_large, sonics (154,087 tracks)

### test_auc by model and feature set

| model | contrast_only | spectral_shape | no_rms | all | rms_only | zcr_only |
|---|---|---|---|---|---|---|
| gaussian_nb | 0.9946 | 0.9940 | 0.9916 | 0.9914 | 0.6906 | 0.3925 |
| extra_trees | 0.9703 | 0.9335 | 0.9447 | 0.9294 | 0.5004 | 0.4676 |
| knn | 0.9517 | 0.9589 | 0.9612 | 0.9586 | 0.4996 | 0.4706 |
| hist_gradient_boosting | 0.9466 | 0.9406 | 0.9371 | 0.9432 | 0.4868 | 0.4543 |
| random_forest | 0.9348 | 0.9118 | 0.8058 | 0.9236 | 0.5016 | 0.4544 |
| decision_tree | 0.9014 | 0.6875 | 0.6916 | 0.7345 | 0.5139 | 0.4518 |
| logreg | 0.8223 | 0.8527 | 0.8552 | 0.7987 | 0.4687 | 0.4020 |
| linear_svm | 0.7943 | 0.8280 | 0.8266 | 0.7729 | 0.4763 | 0.3944 |

### Top 10 runs by test_auc

| # | feature_set | model | test_auc | balanced_accuracy | accuracy | f1_ai | best_cv_auc | cv_test_drop | threshold_gain |
|---|---|---|---|---|---|---|---|---|---|
| 1 | contrast_only | gaussian_nb | 0.9946 | 0.9487 | 0.9304 | 0.9015 | 0.7358 | -0.2588 | 0.0443 |
| 2 | spectral_shape | gaussian_nb | 0.9940 | 0.8695 | 0.8224 | 0.7818 | 0.7431 | -0.2509 | 0.1232 |
| 3 | no_rms | gaussian_nb | 0.9916 | 0.8677 | 0.8199 | 0.7795 | 0.7382 | -0.2534 | 0.1225 |
| 4 | all | gaussian_nb | 0.9914 | 0.8662 | 0.8179 | 0.7775 | 0.7667 | -0.2247 | 0.1240 |
| 5 | contrast_only | extra_trees | 0.9703 | 0.8485 | 0.7991 | 0.7574 | 0.9402 | -0.0301 | 0.0640 |
| 6 | no_rms | knn | 0.9612 | 0.8457 | 0.8002 | 0.7558 | 0.9248 | -0.0364 | 0.0595 |
| 7 | spectral_shape | knn | 0.9589 | 0.8464 | 0.8021 | 0.7571 | 0.9247 | -0.0342 | 0.0543 |
| 8 | all | knn | 0.9586 | 0.8478 | 0.8018 | 0.7580 | 0.9456 | -0.0130 | 0.0476 |
| 9 | contrast_only | knn | 0.9517 | 0.8711 | 0.8298 | 0.7866 | 0.9122 | -0.0395 | 0.0304 |
| 10 | contrast_only | hist_gradient_boosting | 0.9466 | 0.8183 | 0.7633 | 0.7229 | 0.9466 | 0.0000 | 0.0611 |

### Per test dataset: accuracy

Best feature set per model. Empty cells are undefined, e.g. AUC on a dataset with a single class.

| dataset | tracks | gaussian_nb | knn | extra_trees | decision_tree | random_forest | hist_gradient_boosting | logreg | linear_svm |
|---|---|---|---|---|---|---|---|---|---|
| free_music_archive_large | 105013 | 0.8984 | 0.7575 | 0.7126 | 0.6621 | 0.6886 | 0.6669 | 0.5054 | 0.5002 |
| sonics | 49074 | 0.9993 | 0.9846 | 0.9844 | 0.9840 | 0.9801 | 0.9698 | 0.9031 | 0.8805 |

### Feature importance

Permutation importance (AUC drop) averaged over this split's top 10 runs; `runs` counts how many of 
them include the family or feature.

| family | runs | features | total_importance | mean_importance |
|---|---|---|---|---|
| spectral_contrast | 10 | 35 | 0.2382 | 0.0068 |
| rms | 2 | 5 | 0.0050 | 0.0010 |
| spectral_flatness | 6 | 5 | 0.0050 | 0.0010 |
| spectral_bandwidth | 6 | 5 | -0.0004 | -0.0001 |
| zero_crossing_rate | 4 | 5 | -0.0015 | -0.0003 |
| spectral_rolloff | 6 | 5 | -0.0020 | -0.0004 |
| spectral_centroid | 6 | 5 | -0.0032 | -0.0006 |

| feature | family | runs | importance_mean | dataset_eta_squared | label_auc |
|---|---|---|---|---|---|
| spectral_contrast_band_6_q10 | spectral_contrast | 10 | 0.1412 | 0.8973 | 0.7552 |
| spectral_contrast_band_6_median | spectral_contrast | 10 | 0.0495 | 0.9017 | 0.7688 |
| spectral_contrast_band_6_mean | spectral_contrast | 10 | 0.0319 | 0.9006 | 0.7726 |
| spectral_contrast_band_6_q90 | spectral_contrast | 10 | 0.0130 | 0.8641 | 0.7883 |
| spectral_contrast_band_0_q10 | spectral_contrast | 10 | 0.0051 | 0.0075 | 0.5171 |
| spectral_contrast_band_1_median | spectral_contrast | 10 | 0.0051 | 0.0302 | 0.5988 |
| spectral_flatness_q90 | spectral_flatness | 6 | 0.0045 | 0.4981 | 0.7676 |
| spectral_flatness_median | spectral_flatness | 6 | 0.0035 | 0.4128 | 0.7756 |
| spectral_contrast_band_5_q90 | spectral_contrast | 10 | 0.0033 | 0.0874 | 0.6176 |
| spectral_contrast_band_2_median | spectral_contrast | 10 | 0.0027 | 0.0333 | 0.5750 |

`dataset_eta_squared` (from the feature diagnostics) is the share of a feature's variance explained 
by source dataset. Spearman correlation between a feature's importance and that share, 
over the features in those runs: 
0.23.

## jamendo_to_sleepyjesse

train: haim, jamendo_max_caps (34,998 tracks)  |  test: sleepyjesse (20,000 tracks)

### test_auc by model and feature set

| model | all | no_rms | spectral_shape | contrast_only | rms_only | zcr_only |
|---|---|---|---|---|---|---|
| hist_gradient_boosting | 0.8755 | 0.8457 | 0.8457 | 0.7743 | 0.6789 | 0.5029 |
| extra_trees | 0.8390 | 0.8204 | 0.8162 | 0.7784 | 0.6827 | 0.5040 |
| random_forest | 0.8378 | 0.8114 | 0.8157 | 0.7806 | 0.6949 | 0.5087 |
| linear_svm | 0.8374 | 0.8214 | 0.8258 | 0.7518 | 0.5963 | 0.4435 |
| logreg | 0.8327 | 0.8181 | 0.8239 | 0.7553 | 0.6098 | 0.4368 |
| decision_tree | 0.7365 | 0.7137 | 0.7198 | 0.7167 | 0.6656 | 0.5083 |
| knn | 0.7035 | 0.6877 | 0.6986 | 0.6884 | 0.6725 | 0.5063 |
| gaussian_nb | 0.6032 | 0.5890 | 0.5968 | 0.5958 | 0.6228 | 0.5044 |

### Top 10 runs by test_auc

| # | feature_set | model | test_auc | balanced_accuracy | accuracy | f1_ai | best_cv_auc | cv_test_drop | threshold_gain |
|---|---|---|---|---|---|---|---|---|---|
| 1 | all | hist_gradient_boosting | 0.8755 | 0.5731 | 0.5730 | 0.2747 | 0.9977 | 0.1223 | 0.2328 |
| 2 | no_rms | hist_gradient_boosting | 0.8457 | 0.5917 | 0.5917 | 0.3297 | 0.9948 | 0.1491 | 0.1844 |
| 3 | spectral_shape | hist_gradient_boosting | 0.8457 | 0.5898 | 0.5898 | 0.3265 | 0.9945 | 0.1488 | 0.1879 |
| 4 | all | extra_trees | 0.8390 | 0.5719 | 0.5719 | 0.2821 | 0.9955 | 0.1565 | 0.1970 |
| 5 | all | random_forest | 0.8378 | 0.6023 | 0.6023 | 0.3714 | 0.9942 | 0.1564 | 0.1578 |
| 6 | all | linear_svm | 0.8374 | 0.6691 | 0.6691 | 0.5535 | 0.9471 | 0.1096 | 0.1060 |
| 7 | all | logreg | 0.8327 | 0.6706 | 0.6706 | 0.5565 | 0.9474 | 0.1147 | 0.1012 |
| 8 | spectral_shape | linear_svm | 0.8258 | 0.6616 | 0.6616 | 0.5363 | 0.9332 | 0.1074 | 0.1005 |
| 9 | spectral_shape | logreg | 0.8239 | 0.6622 | 0.6622 | 0.5380 | 0.9335 | 0.1095 | 0.0995 |
| 10 | no_rms | linear_svm | 0.8214 | 0.6602 | 0.6602 | 0.5350 | 0.9380 | 0.1166 | 0.0985 |

### Feature importance

Permutation importance (AUC drop) averaged over this split's top 10 runs; `runs` counts how many of 
them include the family or feature.

| family | runs | features | total_importance | mean_importance |
|---|---|---|---|---|
| spectral_contrast | 10 | 35 | 1.4717 | 0.0420 |
| spectral_centroid | 10 | 5 | 0.3340 | 0.0668 |
| spectral_flatness | 10 | 5 | 0.3176 | 0.0635 |
| spectral_rolloff | 10 | 5 | 0.2047 | 0.0409 |
| spectral_bandwidth | 10 | 5 | 0.1405 | 0.0281 |
| rms | 5 | 5 | 0.1004 | 0.0201 |
| zero_crossing_rate | 7 | 5 | 0.0657 | 0.0131 |

| feature | family | runs | importance_mean | dataset_eta_squared | label_auc |
|---|---|---|---|---|---|
| spectral_contrast_band_6_std | spectral_contrast | 10 | 0.1871 | 0.1801 | 0.6783 |
| spectral_centroid_mean | spectral_centroid | 10 | 0.1308 | 0.0197 | 0.5245 |
| spectral_contrast_band_0_std | spectral_contrast | 10 | 0.1130 | 0.0198 | 0.5738 |
| spectral_centroid_q90 | spectral_centroid | 10 | 0.0987 | 0.0490 | 0.5326 |
| spectral_rolloff_mean | spectral_rolloff | 10 | 0.0877 | 0.0141 | 0.5083 |
| spectral_flatness_median | spectral_flatness | 10 | 0.0845 | 0.4128 | 0.7756 |
| spectral_flatness_mean | spectral_flatness | 10 | 0.0845 | 0.3422 | 0.7345 |
| spectral_contrast_band_2_median | spectral_contrast | 10 | 0.0800 | 0.0333 | 0.5750 |
| spectral_bandwidth_mean | spectral_bandwidth | 10 | 0.0751 | 0.0834 | 0.6026 |
| spectral_contrast_band_6_mean | spectral_contrast | 10 | 0.0726 | 0.9006 | 0.7726 |

`dataset_eta_squared` (from the feature diagnostics) is the share of a feature's variance explained 
by source dataset. Spearman correlation between a feature's importance and that share, 
over the features in those runs: 
0.27.

## sleepyjesse

train: aime, free_music_archive_large, haim, jamendo_max_caps, sonics (195,585 tracks)  |  test: sleepyjesse (20,000 tracks)

### test_auc by model and feature set

| model | all | no_rms | spectral_shape | contrast_only | rms_only | zcr_only |
|---|---|---|---|---|---|---|
| hist_gradient_boosting | 0.8599 | 0.8221 | 0.8211 | 0.8201 | 0.5671 | 0.4677 |
| random_forest | 0.8099 | 0.7616 | 0.7587 | 0.7774 | 0.5723 | 0.4695 |
| extra_trees | 0.8012 | 0.7559 | 0.7559 | 0.7724 | 0.5640 | 0.4704 |
| knn | 0.7300 | 0.6922 | 0.7014 | 0.7190 | 0.5624 | 0.4748 |
| decision_tree | 0.7036 | 0.6926 | 0.6809 | 0.7043 | 0.5620 | 0.4740 |
| linear_svm | 0.6791 | 0.6772 | 0.6777 | 0.6453 | 0.4150 | 0.4566 |
| logreg | 0.6739 | 0.6734 | 0.6748 | 0.6647 | 0.4225 | 0.4568 |
| gaussian_nb | 0.4723 | 0.4349 | 0.4312 | 0.4589 | 0.6155 | 0.4571 |

### Top 10 runs by test_auc

| # | feature_set | model | test_auc | balanced_accuracy | accuracy | f1_ai | best_cv_auc | cv_test_drop | threshold_gain |
|---|---|---|---|---|---|---|---|---|---|
| 1 | all | hist_gradient_boosting | 0.8599 | 0.5993 | 0.5993 | 0.3395 | 0.9966 | 0.1367 | 0.1801 |
| 2 | no_rms | hist_gradient_boosting | 0.8221 | 0.5925 | 0.5925 | 0.3221 | 0.9934 | 0.1712 | 0.1570 |
| 3 | spectral_shape | hist_gradient_boosting | 0.8211 | 0.5893 | 0.5893 | 0.3137 | 0.9930 | 0.1719 | 0.1598 |
| 4 | contrast_only | hist_gradient_boosting | 0.8201 | 0.5860 | 0.5860 | 0.3093 | 0.9866 | 0.1665 | 0.1649 |
| 5 | all | random_forest | 0.8099 | 0.5595 | 0.5595 | 0.2183 | 0.9943 | 0.1844 | 0.1775 |
| 6 | all | extra_trees | 0.8012 | 0.5585 | 0.5585 | 0.2136 | 0.9946 | 0.1934 | 0.1729 |
| 7 | contrast_only | random_forest | 0.7774 | 0.5739 | 0.5739 | 0.2725 | 0.9859 | 0.2085 | 0.1385 |
| 8 | contrast_only | extra_trees | 0.7724 | 0.5706 | 0.5706 | 0.2611 | 0.9861 | 0.2136 | 0.1366 |
| 9 | no_rms | random_forest | 0.7616 | 0.5619 | 0.5619 | 0.2269 | 0.9906 | 0.2290 | 0.1332 |
| 10 | spectral_shape | random_forest | 0.7587 | 0.5645 | 0.5645 | 0.2350 | 0.9904 | 0.2318 | 0.1274 |

### Feature importance

Permutation importance (AUC drop) averaged over this split's top 10 runs; `runs` counts how many of 
them include the family or feature.

| family | runs | features | total_importance | mean_importance |
|---|---|---|---|---|
| spectral_contrast | 10 | 35 | 0.3969 | 0.0113 |
| rms | 3 | 5 | 0.0732 | 0.0146 |
| spectral_centroid | 7 | 5 | 0.0362 | 0.0072 |
| spectral_rolloff | 7 | 5 | 0.0258 | 0.0052 |
| spectral_flatness | 7 | 5 | 0.0221 | 0.0044 |
| zero_crossing_rate | 5 | 5 | 0.0087 | 0.0017 |
| spectral_bandwidth | 7 | 5 | 0.0048 | 0.0010 |

| feature | family | runs | importance_mean | dataset_eta_squared | label_auc |
|---|---|---|---|---|---|
| spectral_contrast_band_0_std | spectral_contrast | 10 | 0.0493 | 0.0198 | 0.5738 |
| spectral_contrast_band_0_q90 | spectral_contrast | 10 | 0.0447 | 0.0256 | 0.5988 |
| rms_mean | rms | 3 | 0.0424 | 0.0597 | 0.6940 |
| spectral_contrast_band_5_q10 | spectral_contrast | 10 | 0.0394 | 0.0215 | 0.5558 |
| spectral_contrast_band_6_std | spectral_contrast | 10 | 0.0280 | 0.1801 | 0.6783 |
| spectral_centroid_median | spectral_centroid | 7 | 0.0271 | 0.0139 | 0.5108 |
| spectral_contrast_band_2_median | spectral_contrast | 10 | 0.0257 | 0.0333 | 0.5750 |
| rms_q90 | rms | 3 | 0.0226 | 0.0508 | 0.6766 |
| spectral_contrast_band_1_median | spectral_contrast | 10 | 0.0221 | 0.0302 | 0.5988 |
| spectral_contrast_band_3_median | spectral_contrast | 10 | 0.0179 | 0.0382 | 0.5115 |

`dataset_eta_squared` (from the feature diagnostics) is the share of a feature's variance explained 
by source dataset. Spearman correlation between a feature's importance and that share, 
over the features in those runs: 
-0.19.

## train_big_test_rest

train: free_music_archive_large, sonics (154,087 tracks)  |  test: aime, haim, jamendo_max_caps, sleepyjesse (61,498 tracks)

### test_auc by model and feature set

| model | rms_only | contrast_only | all | spectral_shape | no_rms | zcr_only |
|---|---|---|---|---|---|---|
| gaussian_nb | 0.5945 | 0.4721 | 0.4801 | 0.4796 | 0.4793 | 0.4846 |
| hist_gradient_boosting | 0.5900 | 0.5558 | 0.5236 | 0.5326 | 0.5002 | 0.5129 |
| random_forest | 0.5844 | 0.5361 | 0.5250 | 0.5127 | 0.5193 | 0.5064 |
| knn | 0.5746 | 0.5332 | 0.5269 | 0.5280 | 0.5275 | 0.5167 |
| extra_trees | 0.5727 | 0.5306 | 0.5232 | 0.5231 | 0.5229 | 0.5088 |
| decision_tree | 0.5675 | 0.5352 | 0.5289 | 0.5289 | 0.5287 | 0.5080 |
| logreg | 0.5100 | 0.4348 | 0.5506 | 0.4848 | 0.5069 | 0.4871 |
| linear_svm | 0.5086 | 0.4272 | 0.5346 | 0.4642 | 0.4250 | 0.4867 |

### Top 10 runs by test_auc

| # | feature_set | model | test_auc | balanced_accuracy | accuracy | f1_ai | best_cv_auc | cv_test_drop | threshold_gain |
|---|---|---|---|---|---|---|---|---|---|
| 1 | rms_only | gaussian_nb | 0.5945 | 0.5455 | 0.5391 | 0.5155 | 0.8137 | 0.2192 | 0.0882 |
| 2 | rms_only | hist_gradient_boosting | 0.5900 | 0.5050 | 0.4850 | 0.3254 | 0.9314 | 0.3415 | 0.1030 |
| 3 | rms_only | random_forest | 0.5844 | 0.5132 | 0.4995 | 0.4119 | 0.9322 | 0.3478 | 0.0879 |
| 4 | rms_only | knn | 0.5746 | 0.5049 | 0.4854 | 0.3330 | 0.9293 | 0.3547 | 0.0912 |
| 5 | rms_only | extra_trees | 0.5727 | 0.5105 | 0.4958 | 0.3976 | 0.9326 | 0.3599 | 0.0878 |
| 6 | rms_only | decision_tree | 0.5675 | 0.5179 | 0.5074 | 0.4497 | 0.9162 | 0.3486 | 0.0681 |
| 7 | contrast_only | hist_gradient_boosting | 0.5558 | 0.5182 | 0.4830 | 0.0724 | 1.0000 | 0.4442 | 0.0484 |
| 8 | all | logreg | 0.5506 | 0.5305 | 0.4963 | 0.1198 | 0.9999 | 0.4493 | 0.0232 |
| 9 | contrast_only | random_forest | 0.5361 | 0.5194 | 0.4844 | 0.0771 | 1.0000 | 0.4639 | 0.0194 |
| 10 | contrast_only | decision_tree | 0.5352 | 0.5291 | 0.4948 | 0.1142 | 0.9996 | 0.4644 | 0.0060 |

### Per test dataset: accuracy

Best feature set per model. Empty cells are undefined, e.g. AUC on a dataset with a single class.

| dataset | tracks | hist_gradient_boosting | random_forest | extra_trees | linear_svm | logreg | decision_tree | gaussian_nb | knn |
|---|---|---|---|---|---|---|---|---|---|
| aime | 6500 | 0.2606 | 0.3506 | 0.3305 | 0.5642 | 0.5528 | 0.3868 | 0.5188 | 0.2703 |
| haim | 17000 | 0.4386 | 0.5062 | 0.4904 | 0.7975 | 0.7618 | 0.5441 | 0.5491 | 0.4557 |
| jamendo_max_caps | 17998 | 0.9999 | 0.9999 | 0.9998 | 0.9993 | 0.9992 | 0.9991 | 0.9987 | 0.9982 |
| sleepyjesse | 20000 | 0.5302 | 0.5367 | 0.5402 | 0.5437 | 0.5476 | 0.5406 | 0.5977 | 0.5406 |

### Feature importance

Permutation importance (AUC drop) averaged over this split's top 10 runs; `runs` counts how many of 
them include the family or feature.

| family | runs | features | total_importance | mean_importance |
|---|---|---|---|---|
| spectral_rolloff | 1 | 5 | 0.0802 | 0.0160 |
| rms | 7 | 5 | 0.0394 | 0.0079 |
| spectral_contrast | 4 | 35 | 0.0309 | 0.0009 |
| spectral_centroid | 1 | 5 | 0.0231 | 0.0046 |
| zero_crossing_rate | 1 | 5 | -0.0146 | -0.0029 |
| spectral_bandwidth | 1 | 5 | -0.0346 | -0.0069 |
| spectral_flatness | 1 | 5 | -0.0436 | -0.0087 |

| feature | family | runs | importance_mean | dataset_eta_squared | label_auc |
|---|---|---|---|---|---|
| rms_q90 | rms | 7 | 0.0417 | 0.0508 | 0.6766 |
| spectral_rolloff_mean | spectral_rolloff | 1 | 0.0234 | 0.0141 | 0.5083 |
| spectral_rolloff_q90 | spectral_rolloff | 1 | 0.0216 | 0.0517 | 0.5284 |
| spectral_rolloff_median | spectral_rolloff | 1 | 0.0180 | 0.0097 | 0.5116 |
| spectral_contrast_band_0_q90 | spectral_contrast | 4 | 0.0173 | 0.0256 | 0.5988 |
| rms_mean | rms | 7 | 0.0153 | 0.0597 | 0.6940 |
| spectral_rolloff_q10 | spectral_rolloff | 1 | 0.0136 | 0.0202 | 0.5215 |
| spectral_centroid_median | spectral_centroid | 1 | 0.0135 | 0.0139 | 0.5108 |
| spectral_centroid_q10 | spectral_centroid | 1 | 0.0114 | 0.0259 | 0.5380 |
| spectral_centroid_mean | spectral_centroid | 1 | 0.0104 | 0.0197 | 0.5245 |

`dataset_eta_squared` (from the feature diagnostics) is the share of a feature's variance explained 
by source dataset. Spearman correlation between a feature's importance and that share, 
over the features in those runs: 
-0.27.

## Feature sets

| feature_set | n_features |
|---|---|
| all | 65 |
| contrast_only | 35 |
| no_rms | 60 |
| rms_only | 5 |
| spectral_shape | 55 |
| zcr_only | 5 |

![ROC curve of each model's best run](roc_best_per_model.png)

![Importance by feature family](importance_by_family.png)
