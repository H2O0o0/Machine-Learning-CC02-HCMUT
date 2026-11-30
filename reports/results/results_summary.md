### Test macro-F1 (backbone x classifier)

| backbone | LogReg | RandomForest | SVM |
|---|---|---|---|
| mobilenet_v2 | 0.8914 | 0.8511 | 0.9035 |
| efficientnet_b0 | 0.9187 | 0.8797 | **0.9446** |
| resnet50 | 0.8951 | 0.8928 | 0.8948 |
| vit_b16 | **0.9353** | **0.9120** | 0.9371 |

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
| resnet50 | RandomForest | 0.8988 | 0.9228 | 0.8970 | 0.8928 |
| vit_b16 | LogReg | 0.9405 | **0.9595** | 0.9405 | 0.9353 |
| vit_b16 | SVM | 0.9405 | 0.9563 | 0.9400 | 0.9371 |
| vit_b16 | RandomForest | 0.9187 | 0.9416 | 0.9184 | 0.9120 |

### Cost (dim, params in M, extraction s, fit s, predict s)

| backbone | classifier | dim | params_m | extract_s | fit_s | predict_s |
|---|---|---|---|---|---|---|
| mobilenet_v2 | LogReg | 1280 | 2.22 | 404.00 | 6.17 | 0.01 |
| mobilenet_v2 | SVM | 1280 | 2.22 | 404.00 | 4.75 | 1.26 |
| mobilenet_v2 | RandomForest | 1280 | 2.22 | 404.00 | 34.18 | 0.07 |
| efficientnet_b0 | LogReg | 1280 | 4.01 | 542.00 | 1.40 | 0.01 |
| efficientnet_b0 | SVM | 1280 | 4.01 | 542.00 | 1.87 | 0.41 |
| efficientnet_b0 | RandomForest | 1280 | 4.01 | 542.00 | 30.18 | 0.07 |
| resnet50 | LogReg | 2048 | 23.51 | 395.60 | 8.54 | 0.01 |
| resnet50 | SVM | 2048 | 23.51 | 395.60 | 6.80 | 3.16 |
| resnet50 | RandomForest | 2048 | 23.51 | 395.60 | 38.16 | 0.08 |
| vit_b16 | LogReg | 768 | 85.80 | 1340.00 | 3.78 | 0.01 |
| vit_b16 | SVM | 768 | 85.80 | 1340.00 | 1.98 | 0.52 |
| vit_b16 | RandomForest | 768 | 85.80 | 1340.00 | 57.97 | 0.17 |
