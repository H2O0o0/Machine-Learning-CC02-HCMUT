# Discussion (auto-generated draft - every number comes from reports/results; edit the wording)

## 1. Overall results

Across 12 backbone x classifier combinations the best test macro-F1 is **0.945** (95% bootstrap CI 0.920-0.963; accuracy 0.946) with **efficientnet_b0 + SVM**; the weakest is mobilenet_v2 + RandomForest (0.851). The test set has 504 images (about 31 per class); the half-width of the best model's 95% CI is 2.2 macro-F1 points, so smaller gaps between models should not be over-interpreted.

## 2. Effect of the classifier

Mean macro-F1 over backbones: SVM 0.920, LogReg 0.910, RandomForest 0.884. The best classifier per backbone is SVM (3x), LogReg (1x). Within one backbone the classifier choice changes macro-F1 by 0.036 on average, whereas the gap between the best and the worst backbone (each with its best classifier) is 0.050: the backbone matters more than the classifier.

[TODO interpretation: why LR/SVM/RF rank this way - relate to feature dimension, linear separability of frozen features, class_weight and the Phase 4 tuned hyper-parameters.]

## 3. Effect of the backbone

Ranking by best macro-F1: efficientnet_b0 0.945, vit_b16 0.937, mobilenet_v2 0.903, resnet50 0.895. The best Transformer (vit_b16, 0.937) vs the best CNN (efficientnet_b0, 0.945): difference -0.008 macro-F1 (paired bootstrap 95% CI -0.029..+0.011), i.e. not distinguishable from sampling noise on 504 test images.


[TODO interpretation: relate the ranking to pretraining data/recipe and architecture (cite the ViT/Swin/EfficientNet papers). These are hypotheses - the experiments here do not isolate those factors.]

## 4. Accuracy vs cost

- mobilenet_v2 (CNN): dim 1280, 2.22 M params, extraction 404 s, best classifier SVM -> macro-F1 0.903 (95.6% of the best).
- efficientnet_b0 (CNN): dim 1280, 4.01 M params, extraction 542 s, best classifier SVM -> macro-F1 0.945 (100.0% of the best).
- resnet50 (CNN): dim 2048, 23.51 M params, extraction 396 s, best classifier LogReg -> macro-F1 0.895 (94.8% of the best).
- vit_b16 (Transformer): dim 768, 85.80 M params, extraction 1340 s, best classifier SVM -> macro-F1 0.937 (99.2% of the best).

The smallest backbone (mobilenet_v2, 2.22 M params) reaches 95.6% of the best macro-F1 with 55.4% of efficientnet_b0's parameters.

Extraction time is end-to-end (image decoding included, device recorded in extract_log.csv), so it mixes I/O and model cost.

## 5. Error analysis of the best model

27 of 504 test images are misclassified. Fruit identity is right for 97.8% of the images and the fresh/rotten state for 96.2%. Among the errors, 16 keep the fruit but flip fresh/rotten, 8 get the wrong fruit with the right state, 3 get both wrong.

Most frequent confusions (true -> predicted): RottenStrawberry -> FreshStrawberry (11, 34.4% of that class); RottenGrape -> FreshGrape (5, 16.7% of that class); FreshOrange -> RottenJujube (3, 10.0% of that class); RottenApple -> RottenGuava (2, 6.2% of that class); FreshPomegranate -> FreshApple (2, 6.2% of that class).

Lowest per-class F1: RottenStrawberry 0.79, FreshStrawberry 0.85, FreshOrange 0.87; highest: RottenPomegranate 1.00, RottenOrange 1.00, RottenBanana 1.00.

[TODO interpretation: look at the misclassified images (e.g. mildly rotten fruit, background, augmented-looking samples) before giving a reason.]

## 6. Frozen features vs fine-tuning (bonus)

End-to-end fine-tuning of efficientnet_b0 reaches test macro-F1 0.906 (accuracy 0.913) vs 0.945 for the best frozen-feature pipeline (-0.038). It trains 4.0 M parameters in 64.2 min on cuda, versus a classifier fit of 2.0 s on pre-extracted features.

## 7. Limitations

- One fixed split and one seed; the test set has only 504 images, so rankings of close models are uncertain.
- The train split contains offline-augmented copies of its own originals (never of val/test originals).
- Backbones are frozen ImageNet models; no domain adaptation of the features.
- The test split is used once, for the final evaluation; the models were fitted on the train split only.
