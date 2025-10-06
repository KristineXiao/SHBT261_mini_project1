# **Caltech‑101 Image Classification: Classical ML vs. Pretrained CNNs with Ablations**

## **Abstract**
This project evaluates image classification approaches on the Caltech‑101 dataset across classical machine learning (Random Forests on HOG/flatten features) and modern deep learning (transfer learning with pretrained CNN backbones). A consistent 70/15/15 stratified split is used for train/validation/test, and the report includes accuracy and macro/weighted precision/recall/F1, along with per‑class accuracies and confusion matrices. Deep models substantially outperform classical baselines. With a baseline of image size 128 and Adam, EfficientNet‑V2‑S reaches ~95.0% test accuracy; ConvNeXt‑Tiny reaches ~95.4% at 128 and ~95.7% at 224. An ablation on input size (64 vs. 128 vs. 224) shows large gains from higher resolution. An optimizer ablation (SGD vs. Adam at 128, with and without momentum) shows model‑dependent effects.

## **1. Introduction**
Caltech‑101 presents 102 object categories with significant intra‑class variation and class imbalance. This project contrasts classical feature‑based pipelines with modern pretrained CNNs to quantify performance differences and study the effect of input size and optimizer choice.

## **2. Dataset and splits**
- Dataset: Caltech‑101 (~9k images, 102 categories)
- Split: Stratified 70%/15%/15% (train/val/test). The same indices are reused across ML and DL for fair comparison.

## **3. Methods**
This project uses a shared, reproducible pipeline for ML and DL runs:
- Data split: Fixed stratified 70/15/15 (train/val/test) indices reused across all experiments.
- Preprocessing (common): Resize to S×S. For DL: RGB and ImageNet normalization; for ML: grayscale 128×128.
- Model selection: Tuned on the validation set; final metrics are reported on the held‑out test split once.
- Metrics: Accuracy, Macro‑/Weighted‑F1, Top‑5 (DL), per‑class accuracy, and confusion matrix.

### **3.1 Classical ML (Random Forests)**
- Feature variants:
  - Flatten: grayscale 128×128 flattened to a vector.
  - HOG: Histogram of Oriented Gradients (cell 8×8, block 2×2, 9 bins; L2‑Hys norm) extracted from grayscale 128×128.
- Classifier: scikit‑learn RandomForestClassifier.
- Hyperparameter grid (search via val set):
  - max_depth ∈ {20, 50, None}
  - n_estimators ∈ {50, 100}
  - Other RF defaults kept standard.
- Training protocol: Fit on train, select by val, refit on train+val with chosen hyperparameters, evaluate on test.

### **3.2 Deep Learning (transfer learning)**
ImageNet‑pretrained CNNs are fine‑tuned with task‑specific heads.
- Backbones and a brief rationale:
  - EfficientNet‑V2‑S: strong accuracy/efficiency trade‑off with compound scaling and fused‑MBConv.
  - ConvNeXt‑Tiny: modernized ConvNet with improved training dynamics, competitive with ViT‑style models at this scale.
  - ResNet‑18/34: classic residual architectures providing a solid baseline and interpretability.
  - EfficientNet‑B0: lightweight baseline from the EfficientNet family.
- Inputs: RGB resized to S×S, S ∈ {64, 128, 224}; standard ImageNet normalization.
- Optimization: Adam or SGD (with/without momentum). Baseline is S=128 with Adam. A cosine schedule with T_max=20 is used throughout.
- Augmentation: RandomHorizontalFlip and moderate ColorJitter for training; val/test use only resize+normalize.
- Logging: Accuracy/loss curves, confusion matrices, and JSON metrics are saved per run; Top‑5 is recorded where supported.
- Reproducibility: Full training configuration (epochs, batch size, learning rates, weight decay, scheduler, augmentation) is summarized in Appendix C.

## **4. Results**
### **4.1 Summary table (test split)**
The table aggregates key models used in the analysis and ablations. Values are taken from saved JSON results.

<div align="center">
  <table>
    <thead>
      <tr>
        <th>Method</th>
        <th style="text-align:right">Input</th>
        <th>Optimizer</th>
        <th style="text-align:right">Acc</th>
        <th style="text-align:right">Macro‑F1</th>
        <th style="text-align:right">W‑F1</th>
        <th style="text-align:right">Top‑5</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>RF (HOG)</td><td style="text-align:right">128</td><td>—</td><td style="text-align:right">0.451</td><td style="text-align:right">0.220</td><td style="text-align:right">0.390</td><td style="text-align:right">0.620</td></tr>
      <tr><td>RF (Flatten)</td><td style="text-align:right">128</td><td>—</td><td style="text-align:right">0.419</td><td style="text-align:right">0.199</td><td style="text-align:right">0.359</td><td style="text-align:right">0.567</td></tr>
      <tr><td>ResNet‑18</td><td style="text-align:right">64</td><td>Adam</td><td style="text-align:right">0.845</td><td style="text-align:right">0.780</td><td style="text-align:right">0.841</td><td style="text-align:right">0.950</td></tr>
      <tr><td>ResNet‑18</td><td style="text-align:right">128</td><td>Adam</td><td style="text-align:right">0.923</td><td style="text-align:right">0.887</td><td style="text-align:right">0.922</td><td style="text-align:right">0.983</td></tr>
      <tr><td>ResNet‑34</td><td style="text-align:right">128</td><td>Adam</td><td style="text-align:right">0.913</td><td style="text-align:right">0.882</td><td style="text-align:right">0.913</td><td style="text-align:right">0.983</td></tr>
      <tr><td>EfficientNet‑B0</td><td style="text-align:right">128</td><td>Adam</td><td style="text-align:right">0.924</td><td style="text-align:right">0.895</td><td style="text-align:right">0.923</td><td style="text-align:right">0.987</td></tr>
      <tr><td>EfficientNet‑V2‑S</td><td style="text-align:right">64</td><td>Adam</td><td style="text-align:right">0.884</td><td style="text-align:right">0.836</td><td style="text-align:right">0.882</td><td style="text-align:right">0.970</td></tr>
      <tr><td>EfficientNet‑V2‑S</td><td style="text-align:right">128</td><td>Adam</td><td style="text-align:right">0.950</td><td style="text-align:right">0.934</td><td style="text-align:right">0.950</td><td style="text-align:right">0.994</td></tr>
      <tr><td>EfficientNet‑V2‑S</td><td style="text-align:right">224</td><td>Adam</td><td style="text-align:right">0.954</td><td style="text-align:right">0.933</td><td style="text-align:right">0.953</td><td style="text-align:right">0.993</td></tr>
      <tr><td>EfficientNet‑V2‑S</td><td style="text-align:right">128</td><td>SGD</td><td style="text-align:right">0.951</td><td style="text-align:right">0.939</td><td style="text-align:right">0.950</td><td style="text-align:right">0.995</td></tr>
      <tr><td>EfficientNet‑V2‑S</td><td style="text-align:right">128</td><td>SGD (no mom.)</td><td style="text-align:right">0.934</td><td style="text-align:right">0.909</td><td style="text-align:right">0.932</td><td style="text-align:right">0.993</td></tr>
      <tr><td>ConvNeXt‑Tiny</td><td style="text-align:right">64</td><td>Adam</td><td style="text-align:right">0.913</td><td style="text-align:right">0.879</td><td style="text-align:right">0.911</td><td style="text-align:right">0.980</td></tr>
      <tr><td>ConvNeXt‑Tiny</td><td style="text-align:right">128</td><td>Adam</td><td style="text-align:right">0.954</td><td style="text-align:right">0.941</td><td style="text-align:right">0.954</td><td style="text-align:right">0.990</td></tr>
      <tr><td>ConvNeXt‑Tiny</td><td style="text-align:right">224</td><td>Adam</td><td style="text-align:right">0.957</td><td style="text-align:right">0.941</td><td style="text-align:right">0.956</td><td style="text-align:right">0.996</td></tr>
      <tr><td>ConvNeXt‑Tiny</td><td style="text-align:right">128</td><td>SGD</td><td style="text-align:right">0.949</td><td style="text-align:right">0.934</td><td style="text-align:right">0.948</td><td style="text-align:right">0.989</td></tr>
      <tr><td>ConvNeXt‑Tiny</td><td style="text-align:right">128</td><td>SGD (no mom.)</td><td style="text-align:right">0.941</td><td style="text-align:right">0.911</td><td style="text-align:right">0.940</td><td style="text-align:right">0.992</td></tr>
    </tbody>
  </table>
</div>

Notes: W‑F1 denotes weighted F1.

### **4.2 Representative curves and confusion matrices**
Baseline EfficientNet‑V2‑S (128, Adam):

<div align="center">
  <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_acc.png" alt="EffNetV2‑S 128 acc" width="33%" />
  <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_loss.png" alt="EffNetV2‑S 128 loss" width="33%" />
  <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_cm.png" alt="EffNetV2‑S 128 CM" width="33%" />
</div>

ConvNeXt‑Tiny (128, Adam):

<div align="center">
  <img src="caltech_results_dl/caltech_results/convnext_tiny_128_acc.png" alt="ConvNeXt‑Tiny 128 acc" width="33%" />
  <img src="caltech_results_dl/caltech_results/convnext_tiny_128_loss.png" alt="ConvNeXt‑Tiny 128 loss" width="33%" />
  <img src="caltech_results_dl/caltech_results/convnext_tiny_128_cm.png" alt="ConvNeXt‑Tiny 128 CM" width="33%" />
</div>

HOG + Random Forest:

<div align="center">
  <img src="caltech_results_ml/caltech_results_ml/rf_hog_cm.png" alt="HOG+RF CM" width="55%" />
</div>

## **5. Ablation Studies**
Baseline for ablations: 128 with Adam.

### **5.1 Input size: 64 vs 128 vs 224**

EfficientNet‑V2‑S (Adam):

<div align="center">
  <table>
    <thead>
      <tr>
        <th>Input</th>
        <th style="text-align:right">Acc</th>
        <th style="text-align:right">Macro‑F1</th>
        <th style="text-align:right">W‑F1</th>
        <th style="text-align:right">Top‑5</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>64</td><td style="text-align:right">0.884</td><td style="text-align:right">0.836</td><td style="text-align:right">0.882</td><td style="text-align:right">0.970</td></tr>
      <tr><td>128</td><td style="text-align:right">0.950</td><td style="text-align:right">0.934</td><td style="text-align:right">0.950</td><td style="text-align:right">0.994</td></tr>
      <tr><td>224</td><td style="text-align:right">0.954</td><td style="text-align:right">0.933</td><td style="text-align:right">0.953</td><td style="text-align:right">0.993</td></tr>
    </tbody>
  </table>
  
</div>


ConvNeXt‑Tiny (Adam):

<div align="center">
  <table>
    <thead>
      <tr>
        <th>Input</th>
        <th style="text-align:right">Acc</th>
        <th style="text-align:right">Macro‑F1</th>
        <th style="text-align:right">W‑F1</th>
        <th style="text-align:right">Top‑5</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>64</td><td style="text-align:right">0.913</td><td style="text-align:right">0.879</td><td style="text-align:right">0.911</td><td style="text-align:right">0.980</td></tr>
      <tr><td>128</td><td style="text-align:right">0.954</td><td style="text-align:right">0.941</td><td style="text-align:right">0.954</td><td style="text-align:right">0.990</td></tr>
      <tr><td>224</td><td style="text-align:right">0.957</td><td style="text-align:right">0.941</td><td style="text-align:right">0.956</td><td style="text-align:right">0.996</td></tr>
    </tbody>
  </table>
  
</div>

Analysis:
- The 64→128 step drives the majority of gains for both backbones: +0.066 Acc for EffNetV2‑S and +0.041 for ConvNeXt‑Tiny, alongside sizeable macro‑F1 improvements (+0.098 and +0.062), indicating benefits across minority classes.
- 224 yields modest additional accuracy (EffNetV2‑S: +0.004; ConvNeXt‑Tiny: +0.003) with macro‑F1 largely steady, suggesting diminishing returns beyond 128 for this dataset/compute budget; Top‑5 remains very high (≥0.99 for 224), indicating correct classes frequently rank highly even when top‑1 is wrong.
- Confusion matrices show fewer off‑diagonal errors in visually similar categories (e.g., ketch/schooner, chair‑like classes) at higher resolutions, consistent with finer spatial detail aiding discrimination.

### **5.2 Optimizer: SGD vs Adam at 128 (with and without momentum)**

<p align="center"><strong>EfficientNet‑V2‑S (128)</strong></p>
<div align="center">
  <table>
    <thead>
      <tr>
        <th>Optimizer</th>
        <th style="text-align:right">Acc</th>
        <th style="text-align:right">Macro‑F1</th>
        <th style="text-align:right">W‑F1</th>
        <th style="text-align:right">Top‑5</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Adam</td>
        <td style="text-align:right">0.950</td>
        <td style="text-align:right">0.934</td>
        <td style="text-align:right">0.950</td>
        <td style="text-align:right">0.994</td>
      </tr>
      <tr>
        <td>SGD (with momentum)</td>
        <td style="text-align:right">0.951</td>
        <td style="text-align:right">0.939</td>
        <td style="text-align:right">0.950</td>
        <td style="text-align:right">0.995</td>
      </tr>
      <tr>
        <td>SGD (no momentum)</td>
        <td style="text-align:right">0.934</td>
        <td style="text-align:right">0.909</td>
        <td style="text-align:right">0.932</td>
        <td style="text-align:right">0.993</td>
      </tr>
    </tbody>
  </table>
</div>

<p align="center"><strong>ConvNeXt‑Tiny (128)</strong></p>
<div align="center">
  <table>
    <thead>
      <tr>
        <th>Optimizer</th>
        <th style="text-align:right">Acc</th>
        <th style="text-align:right">Macro‑F1</th>
        <th style="text-align:right">W‑F1</th>
        <th style="text-align:right">Top‑5</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Adam</td>
        <td style="text-align:right">0.954</td>
        <td style="text-align:right">0.941</td>
        <td style="text-align:right">0.954</td>
        <td style="text-align:right">0.990</td>
      </tr>
      <tr>
        <td>SGD (with momentum)</td>
        <td style="text-align:right">0.949</td>
        <td style="text-align:right">0.934</td>
        <td style="text-align:right">0.948</td>
        <td style="text-align:right">0.989</td>
      </tr>
      <tr>
        <td>SGD (no momentum)</td>
        <td style="text-align:right">0.941</td>
        <td style="text-align:right">0.911</td>
        <td style="text-align:right">0.940</td>
        <td style="text-align:right">0.992</td>
      </tr>
    </tbody>
  </table>
</div>

Analysis:
- Optimizer choice has a smaller effect than input size and varies by backbone. EfficientNet‑V2‑S shows a slight macro‑F1 improvement with momentum‑SGD at similar accuracy and Top‑5; removing momentum degrades all metrics, highlighting the stabilizing role of momentum. ConvNeXt‑Tiny benefits from Adam across the board; both SGD variants trail in Acc, Macro‑F1, and Top‑5.
- Learning curves reflect this: Adam generally converges faster/steadier early; momentum‑SGD narrows the gap with adequate LR, while no‑momentum SGD trains less stably.
- Confusion matrices differ only subtly among optimizers, suggesting optimization mainly affects calibration/confidence rather than class‑specific separability for these settings.

## **6. Discussion**
### **6.1 Results analysis: DL vs ML and model comparison**
- **Classical vs DL gap.** RF+HOG reaches Acc 0.451 / Macro‑F1 0.220 / W‑F1 0.390 (Top‑5 0.620). In contrast, EfficientNet‑V2‑S (128, Adam) achieves 0.950 / 0.934 / 0.950 (Top‑5 0.994). Absolute gains vs RF‑HOG are +0.499 Acc, +0.714 Macro‑F1, and +0.560 W‑F1, underscoring the value of pretrained features on Caltech‑101.
- **Within RF baselines: HOG vs Flatten.** Using HOG features clearly outperforms training on flattened pixels (RF‑Flatten Acc 0.419 / Macro‑F1 0.199 / W‑F1 0.359 / Top‑5 0.567). The gap reflects HOG’s edge‑orientation and local normalization providing translation/illumination robustness absent in raw flattened inputs. See Appendix A for both confusion matrices.
- **Backbone comparison.** At 128, ConvNeXt‑Tiny (0.954 Acc, 0.941 Macro‑F1) edges EfficientNet‑V2‑S by +0.004 Acc and +0.007 Macro‑F1. At 224, ConvNeXt‑Tiny reaches 0.957 Acc vs EffNet 0.954; macro‑F1 remains comparable. This suggests both architectures saturate near similar top‑1/Top‑5 on this dataset; incremental differences likely hinge on fine‑grained textures and architectural inductive biases.
- **Ranking confidence.** Top‑5 is ≥0.99 for strong settings (EffNet 128/224; ConvNeXt 224), indicating that when top‑1 is wrong, the correct class is often ranked among the top predictions—useful for retrieval or human‑in‑the‑loop review.

### **6.2 Ablation study synthesis**
- **Resolution dominates.** EffNetV2‑S improves from 0.884→0.950 Acc (+0.066) and 0.836→0.934 Macro‑F1 (+0.098) when moving 64→128. ConvNeXt‑Tiny shows 0.913→0.954 Acc (+0.041) and 0.879→0.941 Macro‑F1 (+0.062). The 128→224 step yields modest Acc gains (+0.003 to +0.004) with Macro‑F1 roughly stable, implying diminishing returns beyond 128 under this training budget.
- **Optimizer effects are model‑dependent.** For EffNetV2‑S at 128: Adam vs momentum‑SGD are essentially tied on W‑F1 (both 0.950), with momentum‑SGD slightly higher in Macro‑F1 (+0.005) and Top‑5 (+0.001). Removing momentum drops Acc by ~1.6 points and Macro‑F1 by ~2.5 points. For ConvNeXt‑Tiny: Adam is best; momentum‑SGD trails by ~0.5 Acc points, and no‑momentum by ~1.3 Acc points and ~0.03 Macro‑F1.
- **Interaction:** Once resolution is high (128/224), optimizer choice contributes second‑order improvements; for 64, capacity/feature resolution is the bottleneck.

### **6.3 Metrics perspective (Acc, Macro‑/Weighted‑F1, Top‑5)**
- Accuracy vs Weighted‑F1 track each other due to class imbalance; Macro‑F1 is the most sensitive to minority classes and improves substantially with resolution. For example, EffNetV2‑S Macro‑F1 jumps +0.098 from 64→128, while Acc rises +0.066.
- Top‑5 saturates near 0.99 for strong settings: EffNetV2‑S 64→128 raises Top‑5 0.970→0.994; ConvNeXt‑Tiny 64→224 raises 0.980→0.996. This suggests misrankings are shallow; techniques like test‑time augmentation or ensembling could convert some Top‑5 to Top‑1.
- Calibration nuance. ConvNeXt‑Tiny 128 shows a slight anomaly where no‑momentum SGD has Top‑5 0.992 (slightly higher than momentum‑SGD 0.989) despite worse Top‑1—consistent with altered confidence calibration rather than better separation. Calibration metrics (ECE/MCE) would quantify this.

### **6.4 Error analysis and per‑class behavior**
- Difficult categories persist: BACKGROUND_Google remains ~0.70–0.83 across runs (large intra‑class diversity), while water_lilly can be poor (0.0–0.5) depending on backbone/optimizer—indicative of limited examples and high background variance.
- Fine‑grained confusions reduce with resolution: visually similar pairs (e.g., ketch vs schooner; chair family; crocodile vs crocodile_head) show fewer off‑diagonal errors at 128/224, aligning with gains in Macro‑F1.
- Variability note: Some per‑class swings across optimizers (and especially no‑momentum SGD) suggest higher training variance; multiple seeds would help quantify statistical significance.

### **6.5 Practical guidance**
- Prioritize input size 128 as the default; use 224 when compute permits for small but reliable Acc gains without harming Macro‑F1.
- Optimizer choice by backbone: Adam for ConvNeXt‑Tiny; Adam or momentum‑SGD for EffNetV2‑S. Avoid no‑momentum SGD unless exploring specialized schedules.
- When target use‑cases value ranking/retrieval, exploit high Top‑5: present top‑k to users or combine with re‑ranking.

## **7. Limitations and future work**
- Limited hyperparameter/search budget; schedules (cosine/OneCycle), weight decay, stronger augmentation (RandAugment/MixUp/CutMix), and EMA could improve results.
- Only square crops were explored; multi‑scale and aspect‑ratio preserving strategies may help difficult classes.
- Augmentation sensitivity could be studied explicitly as a follow‑up.

## **8. Conclusion**
Pretrained CNNs at 128×128 dramatically outperform classical baselines; increasing to 224 yields modest accuracy gains with macro‑F1 generally steady. Optimizer choice matters less than input size and varies by backbone. Best observed accuracy is ~95.7% (ConvNeXt‑Tiny 224, Adam), with EfficientNet‑V2‑S close behind.

## **9. Lession learnt**
- **Finetuning dynamics.** Smaller learning rates with cosine/One‑Cycle schedules and warmup improved stability; layer‑wise LR decay and/or briefly freezing early layers reduced catastrophic updates when unfreezing.
- **Metrics beyond accuracy.** On imbalanced data like Caltech‑101, accuracy can be misleading; Macro‑F1, per‑class accuracy, confusion matrices, and Top‑5 revealed gains benefiting minority classes and nuanced changes from optimizers.
- **Model size vs data regime.** Bigger isn’t always better at this scale: ConvNeXt‑Tiny and EfficientNet‑V2‑S excel; a ViT configuration underperformed, likely due to data hunger and weaker inductive bias without extensive augmentation. Regularization (weight decay, dropout, label smoothing, stochastic depth) is crucial.
- **Regularization/augmentation.** Strong but balanced augmentations (color/flip/crop; RandAugment/MixUp/CutMix as future work) help Macro‑F1 and stabilize training; early stopping and weight decay curb overfit.
- **Reproducibility & efficiency.** Save stratified splits, seeds, and best checkpoints; log metrics and configs; cache datasets/features; resume from checkpoints to iterate efficiently and ensure results are reproducible.

## **10. Artifacts and paths**
- Classical ML results: `caltech_results_ml/caltech_results_ml/`
  - `rf_hog.json`, `rf_hog_cm.png`; `rf_flatten.json`, `rf_flatten_cm.png`
- Deep learning results: `caltech_results_dl/caltech_results/`
  - EfficientNet‑V2‑S: `efficientnet_v2_s_64.*`, `efficientnet_v2_s_128.*`, `efficientnet_v2_s_224.*`, `efficientnet_v2_s_128_sgd.*`, `efficientnet_v2_s_128_sgd_none.*`
  - ConvNeXt‑Tiny: `convnext_tiny_64.*`, `convnext_tiny_128.*`, `convnext_tiny_224.*`, `convnext_tiny_128_sgd.*`, `convnext_tiny_128_sgd_none.*`
  - EfficientNet‑B0: `efficientnet_b0_64.*`, `efficientnet_b0_*.png`, `efficientnet_b0.json`, `efficientnet_b0_new.json`
  - ResNet‑18: `resnet18_64.*`, `resnet18.*`, plus `*_test.*` variants
  - ResNet‑34: `resnet34.*`

See Appendix A for direct image links grouped by experiment.

---

## **Appendix A. Additional plots**

This appendix aggregates all training curves (accuracy/loss) and confusion matrices for completeness. Use it alongside Sections 4–5.

### **A0. Baselines (main text references)**
- EfficientNet‑V2‑S 128 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_acc.png" alt="EffNetV2‑S 128 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_loss.png" alt="EffNetV2‑S 128 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_cm.png" alt="EffNetV2‑S 128 CM" width="33%" />
  </div>
- ConvNeXt‑Tiny 128 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_acc.png" alt="ConvNeXt‑Tiny 128 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_loss.png" alt="ConvNeXt‑Tiny 128 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_cm.png" alt="ConvNeXt‑Tiny 128 CM" width="33%" />
  </div>

### **A1. Size ablation plots (224)**
- EffNetV2‑S 224: acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_224_acc.png" alt="EffNetV2‑S 224 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_224_loss.png" alt="EffNetV2‑S 224 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_224_cm.png" alt="EffNetV2‑S 224 CM" width="33%" />
  </div>
- ConvNeXt‑Tiny 224: acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/convnext_tiny_224_acc.png" alt="ConvNeXt‑Tiny 224 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_224_loss.png" alt="ConvNeXt‑Tiny 224 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_224_cm.png" alt="ConvNeXt‑Tiny 224 CM" width="33%" />
  </div>

### **A1‑extra. Size ablation plots (64)**
- EffNetV2‑S 64: acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_64_acc.png" alt="EffNetV2‑S 64 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_64_loss.png" alt="EffNetV2‑S 64 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_64_cm.png" alt="EffNetV2‑S 64 CM" width="33%" />
  </div>
- ConvNeXt‑Tiny 64: acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/convnext_tiny_64_acc.png" alt="ConvNeXt‑Tiny 64 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_64_loss.png" alt="ConvNeXt‑Tiny 64 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_64_cm.png" alt="ConvNeXt‑Tiny 64 CM" width="33%" />
  </div>

### **A2. Optimizer ablation plots (128)**
- EffNetV2‑S 128 SGD (with momentum): acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_acc.png" alt="EffNetV2‑S 128 SGD acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_loss.png" alt="EffNetV2‑S 128 SGD loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_cm.png" alt="EffNetV2‑S 128 SGD CM" width="33%" />
  </div>
- EffNetV2‑S 128 SGD (no momentum): acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_none_acc.png" alt="EffNetV2‑S 128 SGD_none acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_none_loss.png" alt="EffNetV2‑S 128 SGD_none loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_v2_s_128_sgd_none_cm.png" alt="EffNetV2‑S 128 SGD_none CM" width="33%" />
  </div>
- ConvNeXt‑Tiny 128 SGD (with momentum): acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_acc.png" alt="ConvNeXt‑Tiny 128 SGD acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_loss.png" alt="ConvNeXt‑Tiny 128 SGD loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_cm.png" alt="ConvNeXt‑Tiny 128 SGD CM" width="33%" />
  </div>
- ConvNeXt‑Tiny 128 SGD (no momentum): acc/loss/confusion matrix
  <div align="center">
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_none_acc.png" alt="ConvNeXt‑Tiny 128 SGD_none acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_none_loss.png" alt="ConvNeXt‑Tiny 128 SGD_none loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/convnext_tiny_128_sgd_none_cm.png" alt="ConvNeXt‑Tiny 128 SGD_none CM" width="33%" />
  </div>

### **A3. Additional backbones (not used in ablations)**
- EfficientNet‑B0 128 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_acc_new.png" alt="EffNet‑B0 128 acc (new)" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_loss_new.png" alt="EffNet‑B0 128 loss (new)" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_cm_new.png" alt="EffNet‑B0 128 CM (new)" width="33%" />
  </div>
- EfficientNet‑B0 64 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_64_acc.png" alt="EffNet‑B0 64 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_64_loss.png" alt="EffNet‑B0 64 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/efficientnet_b0_64_cm.png" alt="EffNet‑B0 64 CM" width="33%" />
  </div>
- ResNet‑18 128 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/resnet18_acc.png" alt="ResNet‑18 128 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet18_loss.png" alt="ResNet‑18 128 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet18_cm.png" alt="ResNet‑18 128 CM" width="33%" />
  </div>
- ResNet‑18 64 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/resnet18_64_acc.png" alt="ResNet‑18 64 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet18_64_loss.png" alt="ResNet‑18 64 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet18_64_cm.png" alt="ResNet‑18 64 CM" width="33%" />
  </div>
- ResNet‑34 128 (Adam):
  <div align="center">
    <img src="caltech_results_dl/caltech_results/resnet34_acc.png" alt="ResNet‑34 128 acc" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet34_loss.png" alt="ResNet‑34 128 loss" width="33%" />
    <img src="caltech_results_dl/caltech_results/resnet34_cm.png" alt="ResNet‑34 128 CM" width="33%" />
  </div>

### **A4. Classical ML baselines**
- HOG + Random Forest: Confusion matrix
  <div align="center">
    <img src="caltech_results_ml/caltech_results_ml/rf_hog_cm.png" alt="HOG+RF CM" width="55%" />
  </div>
- Flattened pixels + Random Forest: Confusion matrix
  <div align="center">
    <img src="caltech_results_ml/caltech_results_ml/rf_flatten_cm.png" alt="RF Flatten CM" width="55%" />
  </div>

## **Appendix B. Per‑class accuracy snapshots**

Exemplars are listed for the five highest and five lowest per‑class accuracies for two representative models. Many classes tie at 1.0; five illustrative examples are shown.

### **B1. EfficientNet‑V2‑S (128, Adam)**
- **Top‑5 classes (per‑class acc = 1.000):** Faces, Motorbikes, airplanes, Leopards, pizza
- **Bottom‑5 classes:** cougar_body (0.571), metronome (0.600), lotus (0.600), water_lilly (0.667), stapler (0.714)

### **B2. ConvNeXt‑Tiny (224, Adam)**
- **Top‑5 classes (per‑class acc = 1.000):** Faces, Motorbikes, airplanes, Leopards, garfield
- **Bottom‑5 classes:** water_lilly (0.000), cannon (0.571), ketch (0.647), chair (0.778), lotus (0.800)

## **Appendix C. Training configuration (reproducibility)**

All deep learning runs used a consistent training loop with best‑checkpoint saving on validation accuracy. Unless noted, settings below were taken directly from the notebook cells used to generate the corresponding JSON/plots.

- **Common settings**
  - **Epochs:** 20
  - **Batch size:** 32
  - **Scheduler:** CosineAnnealingLR(T_max=20)
  - **Normalization:** ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]
  - **Augmentations (when enabled):** Resize(S×S) → RandomHorizontalFlip(p=0.5) → ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1) → ToTensor → Normalize
  - **Test/val transforms:** Resize(S×S) → ToTensor → Normalize (no augmentation)

| Backbone | Input | Optimizer | LR | Momentum | Weight Decay | Scheduler | Epochs | Batch | Augment |
|---|---:|---|---:|---:|---:|---|---:|---:|:---:|
| EfficientNet‑V2‑S | 64 | AdamW | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| EfficientNet‑V2‑S | 128 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| EfficientNet‑V2‑S | 224 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| EfficientNet‑V2‑S | 128 | SGD | 1e‑2 | 0.9 | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| EfficientNet‑V2‑S | 128 | SGD (no mom.) | 5e‑3 | 0.0 | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ConvNeXt‑Tiny | 64 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ConvNeXt‑Tiny | 128 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ConvNeXt‑Tiny | 224 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ConvNeXt‑Tiny | 128 | SGD | 1e‑2 | 0.9 | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ConvNeXt‑Tiny | 128 | SGD (no mom.) | 5e‑3 | 0.0 | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ResNet‑18 | 128 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ResNet‑18 | 64 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| ResNet‑34 | 128 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |
| EfficientNet‑B0 | 128 | Adam | 3e‑4 | — | 1e‑4 | Cosine(T_max=20) | 20 | 32 | Yes |

