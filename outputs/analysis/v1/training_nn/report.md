# Results (data version v1)

Runs are ranked by `val_ce` (ascending) within each split. 
Full numbers are in `summary.csv`.

## random_split

Test set: a random 15% of every dataset.

| # | experiment | best_epoch | epochs_run | train_loss | val_loss | val_ce | val_acc | test_ce | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn_features_late | 27 | 30 | 0.0317 | 0.0416 | 0.0416 | 0.9876 | 0.0370 | 0.9882 | 0.9879 | 0.9886 | 0.9883 | 0.9991 |
| 2 | cnn | 28 | 30 | 0.0473 | 0.0486 | 0.0486 | 0.9827 | 0.0397 | 0.9862 | 0.9828 | 0.9898 | 0.9863 | 0.9991 |
| 3 | cnn_features_early | 29 | 30 | 0.0980 | 0.1169 | 0.1169 | 0.9576 | 0.1205 | 0.9547 | 0.9685 | 0.9406 | 0.9543 | 0.9904 |
| 4 | conv_vae | 20 | 27 | 0.1918 | 0.2870 | 0.1442 | 0.9606 | 0.1464 | 0.9620 | 0.9830 | 0.9407 | 0.9614 | 0.9887 |
| 5 | ast | 26 | 30 | 0.2186 | 0.2425 | 0.2425 | 0.8976 | 0.2416 | 0.8975 | 0.9091 | 0.8846 | 0.8967 | 0.9615 |
| 6 | cnn_lstm | 1 | 8 | 0.6935 | 0.6927 | 0.6925 | 0.6383 | 0.6925 | 0.6301 | 0.6501 | 0.5727 | 0.6090 | 0.6967 |

### Test accuracy by dataset

| dataset | n | cnn_features_late | cnn | cnn_features_early | conv_vae | ast | cnn_lstm |
|---|---|---|---|---|---|---|---|
| aime | 855 | 0.9848 | 0.9789 | 0.9520 | 0.9614 | 0.8269 | 0.6690 |
| free_music_archive_large | 2195 | 0.9863 | 0.9859 | 0.9476 | 0.9845 | 0.9303 | 0.6870 |
| haim | 2040 | 0.9966 | 0.9971 | 0.9985 | 0.9936 | 0.9647 | 0.2525 |
| jamendo_max_caps | 2289 | 0.9860 | 0.9760 | 0.9803 | 0.9825 | 0.8873 | 0.6763 |
| sleepyjesse | 2134 | 0.9747 | 0.9770 | 0.8515 | 0.8515 | 0.7427 | 0.5220 |
| sonics | 1994 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9995 |

### Share of AI tracks detected, by generating model

| model | n | cnn_features_late | cnn | cnn_features_early | conv_vae | ast | cnn_lstm |
|---|---|---|---|---|---|---|---|
| AudioLDM 2 Large | 70 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| AudioLDM 2 Music | 68 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MusicGen Large | 64 | 1.0000 | 0.9844 | 1.0000 | 0.9688 | 0.8750 | 0.5938 |
| MusicGen Medium | 61 | 0.9836 | 1.0000 | 1.0000 | 1.0000 | 0.9344 | 0.4426 |
| MusicGen Small | 56 | 1.0000 | 0.9821 | 0.9821 | 1.0000 | 0.9286 | 0.5536 |
| Mustango | 61 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9836 |
| Riffusion | 66 | 1.0000 | 1.0000 | 0.9848 | 0.9848 | 0.9394 | 0.0909 |
| Stable Audio v1 | 74 | 0.9730 | 0.9865 | 0.8919 | 0.9324 | 0.6081 | 0.7027 |
| Stable Audio v2 | 64 | 0.9688 | 1.0000 | 0.9375 | 0.9375 | 0.5312 | 0.9375 |
| Suno v3 | 64 | 0.9375 | 0.9375 | 0.9062 | 0.9531 | 0.8438 | 0.5625 |
| Suno v3.5 | 68 | 1.0000 | 0.9706 | 0.9559 | 0.9853 | 0.7794 | 0.5294 |
| Udio | 57 | 0.9474 | 0.8947 | 0.7193 | 0.7193 | 0.3684 | 0.3684 |
| acestep | 743 | 1.0000 | 1.0000 | 1.0000 | 0.9987 | 0.9933 | 0.2248 |
| lyria-pro3 | 737 | 1.0000 | 1.0000 | 1.0000 | 0.9864 | 0.9634 | 0.0760 |
| musicgen | 560 | 0.9875 | 0.9893 | 0.9946 | 0.9964 | 0.9286 | 0.5214 |
| suno:chirp-v2-xxl-alpha | 81 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| suno:chirp-v3 | 181 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| suno:chirp-v3.5 | 756 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9987 |
| udio:udio-120s | 780 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| udio:udio-30s | 196 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| unknown | 981 | 0.9521 | 0.9613 | 0.6922 | 0.6962 | 0.5352 | 0.3078 |

### Training curves

**cnn_features_late**

![random_split/cnn_features_late](random_split/cnn_features_late/curves.png)

**cnn**

![random_split/cnn](random_split/cnn/curves.png)

**cnn_features_early**

![random_split/cnn_features_early](random_split/cnn_features_early/curves.png)

**conv_vae**

![random_split/conv_vae](random_split/conv_vae/curves.png)

**ast**

![random_split/ast](random_split/ast/curves.png)

**cnn_lstm**

![random_split/cnn_lstm](random_split/cnn_lstm/curves.png)

## sleepyjesse_holdout

Test set: `sleepyjesse`, held out of training entirely.

| # | experiment | best_epoch | epochs_run | train_loss | val_loss | val_ce | val_acc | test_ce | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn_features_late | 29 | 30 | 0.0133 | 0.0167 | 0.0167 | 0.9952 | 3.2750 | 0.6663 | 0.9938 | 0.3288 | 0.4941 | 0.8755 |
| 2 | cnn | 30 | 30 | 0.0255 | 0.0230 | 0.0230 | 0.9922 | 2.9465 | 0.6451 | 0.9767 | 0.2909 | 0.4482 | 0.8155 |
| 3 | conv_vae | 22 | 29 | 0.1629 | 0.1685 | 0.0235 | 0.9929 | 2.8570 | 0.6067 | 0.9751 | 0.2119 | 0.3481 | 0.8004 |
| 4 | cnn_features_early | 22 | 29 | 0.0306 | 0.0293 | 0.0293 | 0.9911 | 2.2483 | 0.6234 | 0.9808 | 0.2450 | 0.3921 | 0.8813 |
| 5 | ast | 28 | 30 | 0.1103 | 0.1015 | 0.1015 | 0.9627 | 1.4671 | 0.5413 | 0.8037 | 0.0987 | 0.1758 | 0.7388 |
| 6 | cnn_lstm | 6 | 13 | 0.6933 | 0.6925 | 0.6925 | 0.5036 | 0.6932 | 0.4956 | 0.4956 | 1.0000 | 0.6628 | 0.4876 |

### Test accuracy by dataset

| dataset | n | cnn_features_late | cnn | conv_vae | cnn_features_early | ast | cnn_lstm |
|---|---|---|---|---|---|---|---|
| sleepyjesse | 19749 | 0.6663 | 0.6451 | 0.6067 | 0.6234 | 0.5413 | 0.4956 |

### Share of AI tracks detected, by generating model

| model | n | cnn_features_late | cnn | conv_vae | cnn_features_early | ast | cnn_lstm |
|---|---|---|---|---|---|---|---|
| unknown | 9788 | 0.3288 | 0.2909 | 0.2119 | 0.2450 | 0.0987 | 1.0000 |

### Training curves

**cnn_features_late**

![sleepyjesse_holdout/cnn_features_late](sleepyjesse_holdout/cnn_features_late/curves.png)

**cnn**

![sleepyjesse_holdout/cnn](sleepyjesse_holdout/cnn/curves.png)

**conv_vae**

![sleepyjesse_holdout/conv_vae](sleepyjesse_holdout/conv_vae/curves.png)

**cnn_features_early**

![sleepyjesse_holdout/cnn_features_early](sleepyjesse_holdout/cnn_features_early/curves.png)

**ast**

![sleepyjesse_holdout/ast](sleepyjesse_holdout/ast/curves.png)

**cnn_lstm**

![sleepyjesse_holdout/cnn_lstm](sleepyjesse_holdout/cnn_lstm/curves.png)
