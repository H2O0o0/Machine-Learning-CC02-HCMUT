### Test macro-F1 (backbone x classifier)

| backbone | LogReg | RandomForest | SVM |
|---|---|---|---|
| mobilenet_v2 | 0.9165 | 0.8596 | 0.9035 |
| efficientnet_b0 | 0.9187 | 0.8637 | 0.9184 |
| resnet50 | 0.9019 | 0.8951 | 0.8928 |
| vit_b16 | **0.9360** | **0.9074** | **0.9346** |

### Test metrics

| backbone | classifier | accuracy | macro_precision | macro_recall | macro_f1 |
|---|---|---|---|---|---|
| mobilenet_v2 | LogReg | 0.9206 | 0.9340 | 0.9191 | 0.9165 |
| mobilenet_v2 | SVM | 0.9127 | 0.9294 | 0.9107 | 0.9035 |
| mobilenet_v2 | RandomForest | 0.8710 | 0.8996 | 0.8691 | 0.8596 |
| efficientnet_b0 | LogReg | 0.9226 | 0.9386 | 0.9219 | 0.9187 |
| efficientnet_b0 | SVM | 0.9206 | 0.9350 | 0.9195 | 0.9184 |
| efficientnet_b0 | RandomForest | 0.8730 | 0.8999 | 0.8711 | 0.8637 |
| resnet50 | LogReg | 0.9067 | 0.9230 | 0.9053 | 0.9019 |
| resnet50 | SVM | 0.9028 | 0.9239 | 0.9008 | 0.8928 |
| resnet50 | RandomForest | 0.9008 | 0.9256 | 0.8987 | 0.8951 |
| vit_b16 | LogReg | **0.9405** | **0.9583** | **0.9405** | **0.9360** |
| vit_b16 | SVM | 0.9385 | 0.9555 | 0.9380 | 0.9346 |
| vit_b16 | RandomForest | 0.9147 | 0.9385 | 0.9143 | 0.9074 |

### Cost (dim, params in M, extraction s, fit s, predict s)

| backbone | classifier | dim | params_m | extract_s | fit_s | predict_s |
|---|---|---|---|---|---|---|
| mobilenet_v2 | LogReg | 1280 | 2.22 | 404.00 | 1.38 | 0.00 |
| mobilenet_v2 | SVM | 1280 | 2.22 | 404.00 | 2.49 | 0.93 |
| mobilenet_v2 | RandomForest | 1280 | 2.22 | 404.00 | 2.11 | 0.05 |
| efficientnet_b0 | LogReg | 1280 | 4.01 | 542.00 | 0.21 | 0.00 |
| efficientnet_b0 | SVM | 1280 | 4.01 | 542.00 | 2.70 | 0.85 |
| efficientnet_b0 | RandomForest | 1280 | 4.01 | 542.00 | 2.03 | 0.05 |
| resnet50 | LogReg | 2048 | 23.51 | 395.60 | 0.34 | 0.00 |
| resnet50 | SVM | 2048 | 23.51 | 395.60 | 3.81 | 1.55 |
| resnet50 | RandomForest | 2048 | 23.51 | 395.60 | 2.68 | 0.05 |
| vit_b16 | LogReg | 768 | 85.80 | 1340.00 | 0.15 | 0.00 |
| vit_b16 | SVM | 768 | 85.80 | 1340.00 | 1.12 | 0.31 |
| vit_b16 | RandomForest | 768 | 85.80 | 1340.00 | 1.66 | 0.06 |
