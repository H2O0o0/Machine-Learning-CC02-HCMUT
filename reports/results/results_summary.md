### Test macro-F1 (backbone x classifier)

| backbone | LogReg | RandomForest | SVM |
|---|---|---|---|
| mobilenet_v2 | 0.8914 | 0.8511 | 0.9035 |
| efficientnet_b0 | 0.9187 | 0.8797 | **0.9446** |
| resnet50 | 0.8951 | 0.8856 | 0.8948 |
| vit_b16 | **0.9353** | **0.9113** | 0.9371 |

### Test metrics

| backbone | classifier | accuracy | macro_precision | macro_recall | macro_f1 |
|---|---|---|---|---|---|
| mobilenet_v2 | LogReg | 0.8988 | 0.9219 | 0.8974 | 0.8914 |
| mobilenet_v2 | SVM | 0.9127 | 0.9294 | 0.9107 | 0.9035 |
| mobilenet_v2 | RandomForest | 0.8651 | 0.8998 | 0.8629 | 0.8511 |
| efficientnet_b0 | LogReg | 0.9226 | 0.9386 | 0.9219 | 0.9187 |
| efficientnet_b0 | SVM | **0.9464** | 0.9551 | **0.9457** | **0.9446** |
| efficientnet_b0 | RandomForest | 0.8869 | 0.9081 | 0.8854 | 0.8797 |
| resnet50 | LogReg | 0.9008 | 0.9217 | 0.8993 | 0.8951 |
| resnet50 | SVM | 0.9048 | 0.9257 | 0.9027 | 0.8948 |
| resnet50 | RandomForest | 0.8929 | 0.9173 | 0.8908 | 0.8856 |
| vit_b16 | LogReg | 0.9405 | **0.9595** | 0.9405 | 0.9353 |
| vit_b16 | SVM | 0.9405 | 0.9563 | 0.9400 | 0.9371 |
| vit_b16 | RandomForest | 0.9187 | 0.9420 | 0.9184 | 0.9113 |

### Cost (dim, params in M, extraction s, fit s, predict s)

| backbone | classifier | dim | params_m | extract_s | fit_s | predict_s |
|---|---|---|---|---|---|---|
| mobilenet_v2 | LogReg | 1280 | 2.22 | 404.00 | 0.92 | 0.00 |
| mobilenet_v2 | SVM | 1280 | 2.22 | 404.00 | 2.40 | 0.92 |
| mobilenet_v2 | RandomForest | 1280 | 2.22 | 404.00 | 2.03 | 0.05 |
| efficientnet_b0 | LogReg | 1280 | 4.01 | 542.00 | 0.28 | 0.00 |
| efficientnet_b0 | SVM | 1280 | 4.01 | 542.00 | 1.04 | 0.23 |
| efficientnet_b0 | RandomForest | 1280 | 4.01 | 542.00 | 1.97 | 0.05 |
| resnet50 | LogReg | 2048 | 23.51 | 395.60 | 0.67 | 0.00 |
| resnet50 | SVM | 2048 | 23.51 | 395.60 | 3.45 | 1.55 |
| resnet50 | RandomForest | 2048 | 23.51 | 395.60 | 2.53 | 0.05 |
| vit_b16 | LogReg | 768 | 85.80 | 1340.00 | 0.40 | 0.00 |
| vit_b16 | SVM | 768 | 85.80 | 1340.00 | 1.07 | 0.26 |
| vit_b16 | RandomForest | 768 | 85.80 | 1340.00 | 3.59 | 0.10 |
