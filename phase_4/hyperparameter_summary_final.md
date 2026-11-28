# Bảng Tổng Hợp Best Hyperparameters (Phase 4)

| Backbone | Classifier | Best Hyperparameters (`params`) | Val Macro-F1 | Val Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| `vit_b16` | Logistic Regression | `C=0.01, class_weight=balanced` | 0.9849 | 0.9850 |
| `vit_b16` | SVM (SVC) | `C=10.0, class_weight=balanced, gamma=scale, kernel=rbf` | 0.9893 | 0.9893 |
| `vit_b16` | Random Forest | `class_weight=balanced, max_depth=None, min_samples_leaf=2, n_estimators=500` | 0.9634 | 0.9635 |
| `mobilenet_v2` | Logistic Regression | `C=0.01, class_weight=balanced` | 0.9805 | 0.9807 |
| `mobilenet_v2` | SVM (SVC) | `C=1.0, class_weight=balanced, gamma=scale, kernel=rbf` | 0.9849 | 0.9850 |
| `mobilenet_v2` | Random Forest | `class_weight=None, max_depth=None, min_samples_leaf=1, n_estimators=200` | 0.9677 | 0.9678 |
| `efficientnet_b0` | Logistic Regression | `C=1.0, class_weight=balanced` | 0.9892 | 0.9893 |
| `efficientnet_b0` | SVM (SVC) | `C=0.1, class_weight=balanced, gamma=scale, kernel=linear` | 0.9893 | 0.9893 |
| `efficientnet_b0` | Random Forest | `class_weight=None, max_depth=None, min_samples_leaf=1, n_estimators=200` | 0.9675 | 0.9678 |
| `resnet50` | Logistic Regression | `C=0.01, class_weight=balanced` | 0.9871 | 0.9871 |
| `resnet50` | SVM (SVC) | `C=10.0, class_weight=balanced, gamma=scale, kernel=rbf` | 0.9893 | 0.9893 |
| `resnet50` | Random Forest | `class_weight=balanced, max_depth=None, min_samples_leaf=2, n_estimators=200` | 0.9786 | 0.9785 |

- Tổng số lượt thử nghiệm đã ghi nhận trong `tuning_log.csv`: **440 / 352**.
