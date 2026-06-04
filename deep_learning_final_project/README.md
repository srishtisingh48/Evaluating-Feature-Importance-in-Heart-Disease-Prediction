# Heart Disease Feature Ablation Study

This project compares which clinical features matter most to two models:

- K-Nearest Neighbors (KNN) - implemented with NumPy
- Multi-Layer Perceptron (MLP neural network) - built with PyTorch

The experiment trains each model on the UCI Heart Disease dataset, measures a baseline score, then removes one feature at a time and retrains the model. If a model's performance drops after removing a feature, that feature is treated as important for that model.

## Methodology

**Feature Ablation Analysis**
- Train baseline model on all 13 features
- Remove one feature at a time, retrain from scratch
- Measure performance drop (accuracy, F1, ROC-AUC)
- Average across 10 random train/test splits for stability
- Higher performance drop = more important feature

**Preprocessing**
- Median imputation for missing values
- One-hot encoding for categorical clinical features
- Standardization (z-score normalization) for continuous features using train set statistics
- Stratified train/test split (preserving class ratios)

## Model Architectures

**KNN (K-Nearest Neighbors)**
- **Implementation**: NumPy-based with L2 distance metric
- **Hyperparameters**: k=5 neighbors, majority voting for classification
- **Decision boundary**: Non-parametric; uses training data directly

**MLP (Multi-Layer Perceptron)**
- **Implementation**: PyTorch with binary cross-entropy-with-logits loss
- **Architecture**: encoded input → 16 → 8 → 1
- **Activation**: ReLU in hidden layers, logits output
- **Regularization**: Dropout (rate=0.35), L2 weight decay (0.01)
- **Optimizer**: Adam (learning rate=0.001)
- **Training**: up to 200 epochs, batch size=16, validation-loss early stopping

## Dataset

UCI Heart Disease dataset with 13 clinical features (*n*=303):

1. **Age** — patient age in years
2. **Sex** — binary: 0=female, 1=male
3. **Chest pain type** — categorical: typical angina, atypical, non-anginal, asymptomatic
4. **Resting blood pressure** — systolic BP in mmHg
5. **Cholesterol** — serum cholesterol in mg/dL
6. **Fasting blood sugar** — binary: >120 mg/dL
7. **Resting ECG** — categorical: normal, ST-T abnormality, LVH
8. **Max heart rate** — max achieved during stress test
9. **Exercise angina** — binary: induced by exercise
10. **Oldpeak** — ST depression induced by exercise relative to rest
11. **ST slope** — slope of peak exercise ST segment
12. **Major vessels** — number of vessels visible on fluoroscopy (0–3)
13. **Thalassemia** — categorical: normal, fixed defect, reversible defect

**Target**: Binary (0=no disease, 1=disease present)

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Data Loading

The script first looks for `data/heart.csv`. If not found, it downloads the processed Cleveland dataset from UCI:

**Accepted CSV formats:**
- Kaggle-style: `target` column explicitly labeled
- UCI-style: 14 columns (13 features + target); target > 0 → disease present

## Run

```bash
python3 src/train.py
```

**Options:**
```bash
python3 src/train.py \
  --data data/heart.csv \
  --repeats 10 \
  --test-size 0.2 \
  --epochs 200 \
  --batch-size 16 \
  --dropout 0.35 \
  --weight-decay 0.01 \
  --validation-size 0.2 \
  --patience 20
```

## Outputs

Results saved to `results/`:

- **`baseline_metrics.csv`**: accuracy, F1, ROC-AUC for each model across all repeats
- **`ablation_results.csv`**: per-repeat, per-feature performance when that feature is removed
- **`feature_importance_summary.csv`**: mean ± std of accuracy/F1/ROC-AUC drops by feature and model
- **`clinical_features_overview.png`**: wide poster figure summarizing the 13 clinical inputs
- **`baseline_accuracy.png`**: bar chart of baseline accuracy (KNN vs MLP)
- **`feature_importance_accuracy.png`**: horizontal bar chart of feature importance (accuracy drop)
- **`feature_importance_f1.png`**: horizontal bar chart of feature importance (F1 drop)

**Interpretation**: Higher drop → more important feature to that model's prediction. The CSVs keep raw drops, including negative values when removing a feature improves performance; the plot clips negative drops to zero for a cleaner poster-ready importance chart.
