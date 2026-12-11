# Plant Recognition Project

End-to-end computer vision and machine learning pipeline for fine-grained plant species identification and disease diagnosis across **38 species-health classes** on the PlantVillage dataset (~54,305 images; 53,761 retained after sharpness filtering)[cite: 19, 27].

Systematically benchmarks classical feature-engineered classifiers, dense neural networks, a lightweight custom CNN, and pretrained transfer-learning backbones (EfficientNetB1, ResNet50), paired with **Grad-CAM** and convolutional feature-map interpretability to verify that predictions rely on true pathological lesions, not background artifacts[cite: 14, 27, 43, 47, 54, 60].

---

## Key Results & Model Comparison

All deep learning models were evaluated on identical stratified splits (**70% train / 15% validation / 15% test**, `seed=42`), while classical ML baselines used an **80/20 split** with z-score standardization and SMOTE oversampling fitted strictly on the training fold to prevent data leakage[cite: 27, 28].

| Model Family | Architecture / Setup | Input Resolution | Trainable Params | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|---:|
| **Baseline Linear** | Logistic Regression (PCA + handcrafted features + SMOTE) | `64×64×3` (flattened) | — | 68.6% | 0.63 | 0.69 |
| **Decision Tree** | CART (`criterion="entropy"`, `max_depth=12`) | `64×64×3` (flattened) | — | 60.3% | 0.54 | 0.62 |
| **Bagging Ensemble** | 1,000 Bootstrap Decision Trees | `64×64×3` (flattened) | — | 77.0% | 0.71 | 0.77 |
| **Random Forest** | Random Forest + handcrafted features | `64×64×3` (flattened) | — | 80.8% | 0.75 | 0.81 |
| **Kernel SVM** | RBF SVM (`C=10`, `gamma=0.1`, GridSearchCV) | `64×64×3` (flattened) | — | 86.3% | 0.82 | 0.86 |
| **Dense Neural Net** | 4-layer MLP + BatchNorm + Dropout (`0.2`) | `64×64×3` (resized) | 3.20M | 76.0% | 0.65 | 0.74 |
| **Custom CNN** | 4 Conv blocks (`32→64→128→256`) + GlobalAvgPool | `256×256×3` | **262K** | 98.0% | 0.98 | 0.98 |
| **Transfer Learning** | **EfficientNetB1** (frozen backbone + fine-tuned top 20 layers) | `240×240×3` | 372K / 6.95M | 98.9% | 0.98 | 0.99 |
| **Transfer Learning** | **ResNet50** (frozen backbone + fine-tuned top 20 layers) | `224×224×3` | 568K / 24.16M | **99.3%** | **0.99** | **0.99** |

> **Key Takeaways**
> - **Spatial structure matters:** Flattening images into 1D vectors (even with 50.3M parameters in an unresized DNN) capped macro F1 at `0.65`, whereas a **262K-parameter custom CNN** jumped to **98.0% accuracy / 0.98 macro F1** by preserving 2D leaf morphology[cite: 36, 40, 43, 44].
> - **Deployment trade-off:** **ResNet50** delivers the highest overall accuracy (**99.3%**) and lowest validation loss, while the **custom CNN** achieves **98.0% accuracy** with ~90× fewer total parameters—ideal for edge or mobile deployment[cite: 43, 50, 59, 60, 61].

---

## Exploratory & Statistical Findings

- **Quality filtering via Laplacian variance:** Images below the 1st percentile sharpness threshold (`Laplacian variance < 35.4`, 544 blurry images) were removed prior to training, retaining **53,761 high-quality images**[cite: 19, 20].
- **Handcrafted discriminative features:** Non-parametric Mann-Whitney U tests ($p < 0.001$) across 39,221 diseased vs. 15,084 healthy leaves confirmed strong statistical separation in **HSV saturation standard deviation** ($r_{rb} = 0.48$, capturing yellowing/browning heterogeneity), **Laplacian blur score** ($r_{rb} = -0.32$), **GLCM contrast** ($r_{rb} = -0.31$), and **Canny edge density** ($r_{rb} = -0.26$)[cite: 23].
- **Grad-CAM & feature-map validation:** Early convolutional filters (`conv_layer1`) isolate serrated leaf margins and primary venation, while deeper layers (`conv_layer3`–`conv_layer4`) and Grad-CAM heatmaps localize necrotic lesions and fungal spots rather than the uniform studio background[cite: 54, 55, 57, 60].

---

## Project Organization

```text
plant-recognition/
├── LICENSE
├── README.md
├── requirements.txt
├── data/                        # Local datasets (gitignored)
│   ├── csv/                     # Extracted metadata & engineered feature matrices
│   ├── plantvillage/            # Primary PlantVillage dataset (38 classes, 54,305 images)
│   ├── newplantdiseases/        # Augmented/segmented PlantVillage derivative (explored)
│   ├── plantdisease/            # Train/valid split derivative (explored)
│   ├── plantseedlings/          # Early-growth weed/crop seedling dataset (explored)
│   └── nonsegmentedv2/          # Non-segmented seedling images (explored)
├── models/                      # Serialized model checkpoints and evaluation summaries
├── notebooks/                   # Numbered EDA, modeling, and Grad-CAM notebooks
├── references/                  # Data dictionaries and documentation
├── reports/
│   ├── Plant recognition project - Report 3 - revised.pdf
│   └── figures/                 # Confusion matrices, learning curves, and Grad-CAM plots
└── src/
    ├── __init__.py
    ├── features/
    │   └── build_features.py    # Blur filtering, RGB/HSV stats, GLCM texture, edge density, PCA
    ├── models/
    │   ├── train_ml_model.py    # Logistic Regression, Decision Trees, Bagging, RF, GridSearch SVM
    │   ├── dnn_model.py         # Baseline & 64x64 resized Dense Neural Networks
    │   ├── cnn_model.py         # Custom 4-block CNN + Grad-CAM & filter visualization
    │   ├── efficientnet_model.py# EfficientNetB1 transfer learning + top-20 layer fine-tuning
    │   └── resnet_model.py      # ResNet50 transfer learning + top-20 layer fine-tuning
    └── visualization/
        └── visualize.py         # EDA distributions, t-SNE embeddings, confusion matrices

```

## Environment setup
```bash
git clone [https://github.com/benayb/plant-recognition.git](https://github.com/benayb/plant-recognition.git)
cd plant-recognition
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation
```text
Download the PlantVillage Dataset and place the class folders inside data/plantvillage/
```

## Feature Engineering and Training
#### Extract metadata, filter blurry images, and compute color/texture/edge features
```bash
python -m src.features.build_features
```

#### Train classical ML baselines (LogReg, Decision Tree, Bagging, Random Forest, GridSearch SVM)
```bash
python -m src.models.train_ml_model
```

#### Train deep learning architectures
```bash
python -m src.models.dnn_model
python -m src.models.cnn_model
python -m src.models.efficientnet_model
python -m src.models.resnet_model
```

## Limitations & Future Work

- Lab-to-field domain shift: PlantVillage images were captured against uniform gray backgrounds with centered leaves; fine-tuning on in-field datasets with complex foliage backgrounds, variable lighting, and partial occlusion is required before field deployment
- Class imbalance: Minority classes (e.g., Potato healthy, Raspberry) exhibit lower recall in classical models; focal loss or targeted geometric/photometric augmentation can further tighten per-class parity
- Edge inference: Exporting the 262K-parameter custom CNN or quantized MobileNet/EfficientNet variants to TensorFlow Lite / ONNX for mobile or drone-based crop scouting

## Authors
Benay Baskurt
Paula Martorell
