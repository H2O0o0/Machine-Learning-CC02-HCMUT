# Combined Backbone × Classifier Performance & Efficiency Summary

## 1. Combined Comparison Table (Test Set)

This table consolidates test-set evaluation metrics alongside feature embedding dimensions (`Dim`), backbone parameter counts (`Params`), and execution times (`Extract`, `Fit`, and `Predict` in seconds) across all 12 `(Backbone, Classifier)` combinations.

| Backbone | Classifier | Dim | Params (M) | Extract (s) | Fit (s) | Predict (s) | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI (Macro-F1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenet_v2` | LogReg | 1280 | 2.22 | 404.0 | 0.92 | 0.003 | 0.8988 | 0.9219 | 0.8974 | 0.8914 | [0.8588, 0.9211] |
| `mobilenet_v2` | SVM | 1280 | 2.22 | 404.0 | 2.40 | 0.917 | 0.9127 | 0.9294 | 0.9107 | 0.9035 | [0.8732, 0.9312] |
| `mobilenet_v2` | RandomForest | 1280 | 2.22 | 404.0 | 2.03 | 0.048 | 0.8651 | 0.8998 | 0.8629 | 0.8511 | [0.8147, 0.8856] |
| `efficientnet_b0` | LogReg | 1280 | 4.01 | 542.0 | 0.28 | 0.003 | 0.9226 | 0.9386 | 0.9219 | 0.9187 | [0.8902, 0.9445] |
| `efficientnet_b0` | SVM | 1280 | 4.01 | 542.0 | 1.04 | 0.233 | **0.9464** | 0.9551 | **0.9457** | **0.9446** | **[0.9215, 0.9648]** |
| `efficientnet_b0` | RandomForest | 1280 | 4.01 | 542.0 | 1.97 | 0.048 | 0.8869 | 0.9081 | 0.8854 | 0.8797 | [0.8469, 0.9104] |
| `resnet50` | LogReg | 2048 | 23.51 | **395.6** | 0.67 | 0.003 | 0.9008 | 0.9217 | 0.8993 | 0.8951 | [0.8635, 0.9242] |
| `resnet50` | SVM | 2048 | 23.51 | **395.6** | 3.45 | 1.549 | 0.9048 | 0.9257 | 0.9027 | 0.8948 | [0.8631, 0.9240] |
| `resnet50` | RandomForest | 2048 | 23.51 | **395.6** | 2.53 | 0.048 | 0.8929 | 0.9173 | 0.8908 | 0.8856 | [0.8532, 0.9158] |
| `vit_b16` | LogReg | **768** | 85.80 | 1340.0 | 0.40 | **0.002** | 0.9405 | **0.9595** | 0.9405 | 0.9353 | [0.9104, 0.9576] |
| `vit_b16` | SVM | **768** | 85.80 | 1340.0 | 1.07 | 0.257 | 0.9405 | 0.9563 | 0.9400 | 0.9371 | [0.9125, 0.9591] |
| `vit_b16` | RandomForest | **768** | 85.80 | 1340.0 | 3.59 | 0.101 | 0.9187 | 0.9420 | 0.9184 | 0.9113 | [0.8818, 0.9378] |

---
