"""Feature ablation experiment: KNN vs PyTorch MLP (no scikit-learn).

Preprocessing: median imputation, one-hot encoding for categorical clinical
features, and standardization for continuous clinical features.
Models built with NumPy (KNN) and PyTorch (MLP).
Metrics computed with NumPy.

MODEL SPECIFICATIONS:
  KNN:
    - k=5 neighbors
    - L2 distance metric
    - Majority voting classification
  
  MLP:
    - Architecture after encoding: input → 16 → 8 → 1
    - Dropout rate: 0.35
    - L2 regularization (weight_decay): 0.01
    - Optimizer: Adam (lr=0.001)
    - Training: early stopping on validation loss
    - Activation: ReLU (hidden), logits output

PREPROCESSING:
  - Median imputation for missing values (fit on train, apply to test)
  - One-hot encoding for categorical features
  - Standardization for continuous features (z-score, fit on train, apply to test)
  - Stratified train/test split (preserve class ratios)

DATASET: UCI Heart Disease (13 clinical features, n=303)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.error import URLError

os.environ.setdefault("MPLCONFIGDIR", str(Path("results/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

UCI_COLUMNS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_blood_pressure",
    "cholesterol",
    "fasting_blood_sugar",
    "resting_ecg",
    "max_heart_rate",
    "exercise_induced_angina",
    "oldpeak",
    "slope",
    "num_major_vessels",
    "thalassemia",
    "target",
]

DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "chest_pain_type": "Chest pain type",
    "resting_blood_pressure": "Resting blood pressure",
    "cholesterol": "Cholesterol",
    "fasting_blood_sugar": "Fasting blood sugar",
    "resting_ecg": "Resting ECG",
    "max_heart_rate": "Max heart rate",
    "exercise_induced_angina": "Exercise angina",
    "oldpeak": "Oldpeak",
    "slope": "ST slope",
    "num_major_vessels": "Major vessels",
    "thalassemia": "Thalassemia",
}

CATEGORICAL_FEATURES = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "resting_ecg",
    "exercise_induced_angina",
    "slope",
    "num_major_vessels",
    "thalassemia",
]

CONTINUOUS_FEATURES = [
    "age",
    "resting_blood_pressure",
    "cholesterol",
    "max_heart_rate",
    "oldpeak",
]

# Known UCI Cleveland code levels. Extra levels found in the training split are
# added automatically so Kaggle-style variants still run.
CATEGORY_LEVELS = {
    "sex": [0, 1],
    "chest_pain_type": [1, 2, 3, 4],
    "fasting_blood_sugar": [0, 1],
    "resting_ecg": [0, 1, 2],
    "exercise_induced_angina": [0, 1],
    "slope": [1, 2, 3],
    "num_major_vessels": [0, 1, 2, 3],
    "thalassemia": [3, 6, 7],
}


# ============================================================================
# PREPROCESSING UTILITIES (NumPy / Pandas only)
# ============================================================================

def impute_median(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Impute missing values with median. Returns (imputed_data, medians)."""
    imputed = data.copy()
    medians = np.nanmedian(data, axis=0)
    for i in range(imputed.shape[1]):
        mask = np.isnan(imputed[:, i])
        imputed[mask, i] = medians[i]
    return imputed, medians


def apply_impute(data: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Apply pre-computed medians to data."""
    imputed = data.copy()
    for i in range(imputed.shape[1]):
        mask = np.isnan(imputed[:, i])
        imputed[mask, i] = medians[i]
    return imputed


def standardize(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize data. Returns (scaled_data, means, stds)."""
    means = np.mean(data, axis=0)
    stds = np.std(data, axis=0, ddof=0)
    stds[stds == 0] = 1.0  # Avoid division by zero
    scaled = (data - means) / stds
    return scaled, means, stds


def apply_standardize(data: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Apply pre-computed standardization."""
    stds_safe = stds.copy()
    stds_safe[stds_safe == 0] = 1.0
    return (data - means) / stds_safe


def stratified_train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/test split preserving class ratios."""
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(y)
    n_test = int(n_samples * test_size)
    
    # Get indices per class
    classes = np.unique(y)
    train_idx = []
    test_idx = []
    
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        np.random.shuffle(cls_idx)
        cls_test_size = max(1, int(len(cls_idx) * test_size))
        test_idx.extend(cls_idx[:cls_test_size])
        train_idx.extend(cls_idx[cls_test_size:])
    
    x_train = x[train_idx]
    x_test = x[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    return x_train, x_test, y_train, y_test


def stratified_split_indices(
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return stratified train/test indices preserving class ratios."""
    if random_state is not None:
        rng = np.random.default_rng(random_state)
    else:
        rng = np.random.default_rng()

    train_idx = []
    test_idx = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        cls_test_size = max(1, int(len(cls_idx) * test_size))
        test_idx.extend(cls_idx[:cls_test_size])
        train_idx.extend(cls_idx[cls_test_size:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx), np.array(test_idx)


def preprocess_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[int]]]:
    """Impute, encode, and scale features.

    Returns train/test encoded arrays plus a map from original clinical feature
    names to encoded column positions. Ablation removes these groups.
    """
    train = train_df[feature_columns].copy()
    test = test_df[feature_columns].copy()

    medians = train.median(numeric_only=True)
    train = train.fillna(medians)
    test = test.fillna(medians)

    encoded_train_parts = []
    encoded_test_parts = []
    feature_groups: Dict[str, List[int]] = {}
    next_col = 0

    for feature in feature_columns:
        if feature in CONTINUOUS_FEATURES:
            train_values = train[[feature]].to_numpy(dtype=np.float32)
            test_values = test[[feature]].to_numpy(dtype=np.float32)
            train_scaled, means, stds = standardize(train_values)
            test_scaled = apply_standardize(test_values, means, stds)

            encoded_train_parts.append(train_scaled)
            encoded_test_parts.append(test_scaled)
            feature_groups[feature] = [next_col]
            next_col += 1
            continue

        if feature not in CATEGORICAL_FEATURES:
            raise ValueError(f"Feature {feature!r} is neither continuous nor categorical.")

        known_levels = CATEGORY_LEVELS.get(feature, [])
        train_levels = train[feature].round().astype(int).unique().tolist()
        levels = sorted(set(known_levels).union(train_levels))

        train_values = train[feature].round().astype(int)
        test_values = test[feature].round().astype(int)

        train_encoded = np.column_stack(
            [(train_values == level).to_numpy(dtype=np.float32) for level in levels]
        )
        test_encoded = np.column_stack(
            [(test_values == level).to_numpy(dtype=np.float32) for level in levels]
        )

        encoded_train_parts.append(train_encoded)
        encoded_test_parts.append(test_encoded)
        feature_groups[feature] = list(range(next_col, next_col + len(levels)))
        next_col += len(levels)

    return (
        np.hstack(encoded_train_parts).astype(np.float32),
        np.hstack(encoded_test_parts).astype(np.float32),
        feature_groups,
    )


# ============================================================================
# METRICS (NumPy only)
# ============================================================================

def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy = TP + TN / total."""
    return np.mean(y_true == y_pred)


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 score for binary classification."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return f1


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC score using trapezoidal rule."""
    # Sort by score descending
    sorted_idx = np.argsort(-y_score)
    y_sorted = y_true[sorted_idx]
    
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    if n_pos == 0 or n_neg == 0:
        return np.nan
    
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    
    tpr = tp / n_pos
    fpr = fp / n_neg
    
    # Trapezoidal rule
    auc = np.trapezoid(tpr, fpr)
    return auc


# ============================================================================
# MODELS
# ============================================================================

class PyTorchMLP(nn.Module):
    """Compact MLP with dropout for small tabular data."""
    
    def __init__(self, input_size: int, hidden_sizes: list[int] = None, dropout_rate: float = 0.35):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [16, 8]
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KNN vs PyTorch MLP ablation study (no sklearn).")
    parser.add_argument("--data", type=Path, default=Path("data/heart.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=493)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=20)
    return parser.parse_args()


def load_heart_data(path: Path) -> pd.DataFrame:
    """Load heart disease data from local CSV or download from UCI."""
    if path.exists():
        print(f"Loading local dataset from {path}")
        df = pd.read_csv(path)
    else:
        print("Local data file not found. Downloading UCI Cleveland dataset...")
        try:
            df = pd.read_csv(UCI_CLEVELAND_URL, names=UCI_COLUMNS, na_values="?")
        except URLError as exc:
            raise RuntimeError(f"Could not download from {UCI_CLEVELAND_URL}") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Saved downloaded dataset to {path}")

    # Normalize column names
    df = df.copy()
    if len(df.columns) == len(UCI_COLUMNS) and "target" not in df.columns:
        df.columns = UCI_COLUMNS
    else:
        rename_map = {
            "cp": "chest_pain_type",
            "trestbps": "resting_blood_pressure",
            "chol": "cholesterol",
            "fbs": "fasting_blood_sugar",
            "restecg": "resting_ecg",
            "thalach": "max_heart_rate",
            "exang": "exercise_induced_angina",
            "ca": "num_major_vessels",
            "thal": "thalassemia",
            "num": "target",
        }
        df = df.rename(columns=rename_map)

    # Convert to numeric, handle missing
    df = df.replace("?", np.nan)
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Binary target: disease present (1) or absent (0)
    df = df.dropna(subset=["target"]).copy()
    df["target"] = (df["target"] > 0).astype(int)
    return df


def train_pytorch_mlp(
    model: nn.Module,
    train_loader: DataLoader,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epochs: int,
    patience: int,
) -> int:
    """Train MLP with early stopping and return the number of epochs used."""
    x_val = x_val.to(device)
    y_val = y_val.to(device)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(x_batch).squeeze()
            loss = criterion(logits, y_batch.float())
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val).squeeze()
            val_loss = criterion(val_logits, y_val.float()).item()

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    return best_epoch


def evaluate_knn(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, k: int = 5) -> Dict[str, float]:
    """Evaluate KNN using numpy-based nearest neighbor computation."""
    # Pairwise distances
    dists = np.linalg.norm(x_test[:, None, :] - x_train[None, :, :], axis=2)
    neighbors_idx = np.argpartition(dists, kth=min(k - 1, len(y_train) - 1), axis=1)[:, :k]
    
    # Majority vote
    preds = []
    probs = []
    for i in range(neighbors_idx.shape[0]):
        neigh_labels = y_train[neighbors_idx[i]]
        prob = neigh_labels.mean()
        pred = int(prob >= 0.5)
        preds.append(pred)
        probs.append(prob)
    
    preds = np.array(preds)
    probs = np.array(probs)
    
    return {
        "accuracy": compute_accuracy(y_test, preds),
        "f1": compute_f1(y_test, preds),
        "roc_auc": compute_roc_auc(y_test, probs),
    }


def evaluate_mlp(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor, device: str) -> Dict[str, float]:
    """Evaluate MLP model."""
    model.eval()
    with torch.no_grad():
        x_test = x_test.to(device)
        y_test = y_test.to(device)
        
        logits = model(x_test)
        outputs = torch.sigmoid(logits).cpu().numpy().squeeze()
        preds = (outputs >= 0.5).astype(int)
        y_true = y_test.cpu().numpy()
        
        return {
            "accuracy": compute_accuracy(y_true, preds),
            "f1": compute_f1(y_true, preds),
            "roc_auc": compute_roc_auc(y_true, outputs),
        }


def run_experiment(
    df: pd.DataFrame,
    repeats: int,
    test_size: float,
    seed: int,
    device: str,
    epochs: int,
    batch_size: int,
    dropout: float,
    weight_decay: float,
    validation_size: float,
    patience: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run ablation experiment."""
    feature_columns = [col for col in df.columns if col != "target"]
    y_data = df["target"].values.astype(int)

    baseline_rows = []
    ablation_rows = []

    for repeat in range(repeats):
        split_seed = seed + repeat
        
        # Stratified split
        train_idx, test_idx = stratified_split_indices(
            y_data, test_size=test_size, random_state=split_seed
        )
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]
        y_train = y_data[train_idx]
        y_test = y_data[test_idx]

        x_train_scaled, x_test_scaled, feature_groups = preprocess_features(
            train_df, test_df, feature_columns
        )

        mlp_train_idx, mlp_val_idx = stratified_split_indices(
            y_train, test_size=validation_size, random_state=split_seed + 10_000
        )
        
        # Baseline: all features
        baseline_by_model = {}
        
        # KNN baseline
        knn_metrics = evaluate_knn(x_train_scaled, y_train, x_test_scaled, y_test, k=5)
        baseline_by_model["KNN"] = knn_metrics
        baseline_rows.append({
            "repeat": repeat,
            "model": "KNN",
            **knn_metrics,
        })
        
        # MLP baseline
        torch.manual_seed(split_seed)
        np.random.seed(split_seed)
        
        x_mlp_train_tensor = torch.FloatTensor(x_train_scaled[mlp_train_idx])
        y_mlp_train_tensor = torch.LongTensor(y_train[mlp_train_idx])
        x_val_tensor = torch.FloatTensor(x_train_scaled[mlp_val_idx])
        y_val_tensor = torch.LongTensor(y_train[mlp_val_idx])
        x_test_tensor = torch.FloatTensor(x_test_scaled)
        y_test_tensor = torch.LongTensor(y_test)
        
        mlp_model = PyTorchMLP(input_size=x_train_scaled.shape[1], dropout_rate=dropout).to(device)
        optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.001, weight_decay=weight_decay)
        criterion = nn.BCEWithLogitsLoss()
        
        train_dataset = TensorDataset(x_mlp_train_tensor, y_mlp_train_tensor)
        train_generator = torch.Generator()
        train_generator.manual_seed(split_seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=train_generator,
        )
        
        mlp_epochs = train_pytorch_mlp(
            mlp_model,
            train_loader,
            x_val_tensor,
            y_val_tensor,
            optimizer,
            criterion,
            device,
            epochs,
            patience,
        )
        
        mlp_metrics = evaluate_mlp(mlp_model, x_test_tensor, y_test_tensor, device)
        baseline_by_model["MLP"] = mlp_metrics
        baseline_rows.append({
            "repeat": repeat,
            "model": "MLP",
            "epochs_trained": mlp_epochs,
            **mlp_metrics,
        })
        
        # Feature ablation
        for feature in feature_columns:
            # Remove feature
            x_train_reduced = np.delete(x_train_scaled, feature_groups[feature], axis=1)
            x_test_reduced = np.delete(x_test_scaled, feature_groups[feature], axis=1)
            
            # KNN ablation
            knn_abl_metrics = evaluate_knn(x_train_reduced, y_train, x_test_reduced, y_test, k=5)
            ablation_rows.append({
                "repeat": repeat,
                "model": "KNN",
                "removed_feature": feature,
                "removed_feature_label": DISPLAY_NAMES.get(feature, feature),
                "accuracy": knn_abl_metrics["accuracy"],
                "f1": knn_abl_metrics["f1"],
                "roc_auc": knn_abl_metrics["roc_auc"],
                "accuracy_drop": baseline_by_model["KNN"]["accuracy"] - knn_abl_metrics["accuracy"],
                "f1_drop": baseline_by_model["KNN"]["f1"] - knn_abl_metrics["f1"],
                "roc_auc_drop": baseline_by_model["KNN"]["roc_auc"] - knn_abl_metrics["roc_auc"],
            })
            
            # MLP ablation
            torch.manual_seed(split_seed)
            np.random.seed(split_seed)
            
            x_mlp_train_reduced_tensor = torch.FloatTensor(x_train_reduced[mlp_train_idx])
            x_val_reduced_tensor = torch.FloatTensor(x_train_reduced[mlp_val_idx])
            x_test_reduced_tensor = torch.FloatTensor(x_test_reduced)
            
            mlp_abl_model = PyTorchMLP(input_size=x_train_reduced.shape[1], dropout_rate=dropout).to(device)
            optimizer_abl = torch.optim.Adam(mlp_abl_model.parameters(), lr=0.001, weight_decay=weight_decay)
            
            train_dataset_abl = TensorDataset(x_mlp_train_reduced_tensor, y_mlp_train_tensor)
            train_generator_abl = torch.Generator()
            train_generator_abl.manual_seed(split_seed)
            train_loader_abl = DataLoader(
                train_dataset_abl,
                batch_size=batch_size,
                shuffle=True,
                generator=train_generator_abl,
            )
            
            mlp_abl_epochs = train_pytorch_mlp(
                mlp_abl_model,
                train_loader_abl,
                x_val_reduced_tensor,
                y_val_tensor,
                optimizer_abl,
                criterion,
                device,
                epochs,
                patience,
            )
            
            mlp_abl_metrics = evaluate_mlp(mlp_abl_model, x_test_reduced_tensor, y_test_tensor, device)
            ablation_rows.append({
                "repeat": repeat,
                "model": "MLP",
                "removed_feature": feature,
                "removed_feature_label": DISPLAY_NAMES.get(feature, feature),
                "epochs_trained": mlp_abl_epochs,
                "accuracy": mlp_abl_metrics["accuracy"],
                "f1": mlp_abl_metrics["f1"],
                "roc_auc": mlp_abl_metrics["roc_auc"],
                "accuracy_drop": baseline_by_model["MLP"]["accuracy"] - mlp_abl_metrics["accuracy"],
                "f1_drop": baseline_by_model["MLP"]["f1"] - mlp_abl_metrics["f1"],
                "roc_auc_drop": baseline_by_model["MLP"]["roc_auc"] - mlp_abl_metrics["roc_auc"],
            })

    return pd.DataFrame(baseline_rows), pd.DataFrame(ablation_rows)


def summarize_ablation(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize ablation results."""
    summary = (
        ablation_df.groupby(["model", "removed_feature", "removed_feature_label"])
        .agg(
            accuracy_drop_mean=("accuracy_drop", "mean"),
            accuracy_drop_std=("accuracy_drop", "std"),
            f1_drop_mean=("f1_drop", "mean"),
            f1_drop_std=("f1_drop", "std"),
            roc_auc_drop_mean=("roc_auc_drop", "mean"),
            roc_auc_drop_std=("roc_auc_drop", "std"),
        )
        .reset_index()
        .sort_values(["model", "accuracy_drop_mean"], ascending=[True, False])
    )
    return summary


def plot_feature_importance(
    summary: pd.DataFrame,
    metric: str,
    output_path: Path,
) -> None:
    """Plot poster-ready feature importance as grouped horizontal bars."""
    metric_column = f"{metric}_drop_mean"
    models = list(summary["model"].unique())
    plotting_summary = summary.copy()
    plotting_summary[f"{metric_column}_positive"] = plotting_summary[metric_column].clip(lower=0)

    features = (
        plotting_summary.groupby("removed_feature_label")[f"{metric_column}_positive"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )

    y_positions = np.arange(len(features))
    total_bar_height = 0.72
    bar_height = total_bar_height / max(1, len(models))
    offsets = np.linspace(
        -total_bar_height / 2 + bar_height / 2,
        total_bar_height / 2 - bar_height / 2,
        len(models),
    )

    fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.45)))
    for offset, model_name in zip(offsets, models):
        model_summary = plotting_summary[plotting_summary["model"] == model_name].set_index(
            "removed_feature_label"
        )
        values = [model_summary.loc[feature, f"{metric_column}_positive"] for feature in features]
        ax.barh(
            y_positions + offset,
            values,
            height=bar_height,
            label=model_name,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(features)
    ax.set_xlabel(f"Mean {metric.replace('_', ' ').title()} Loss After Removing Feature")
    ax.set_title(f"Feature Importance by {metric.replace('_', ' ').title()} Ablation")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_baseline_metric(
    baseline: pd.DataFrame,
    metric: str,
    output_path: Path,
) -> None:
    """Plot baseline model performance as a simple bar chart."""
    summary = baseline.groupby("model")[metric].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.bar(
        summary["model"],
        summary["mean"],
        yerr=summary["std"],
        capsize=5,
        color=["#2f6f9f", "#c35f2a"][: len(summary)],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Baseline {metric.replace('_', ' ').title()} by Model")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for index, row in summary.iterrows():
        label_y = min(row["mean"] + row["std"] + 0.025, 0.98)
        ax.text(index, label_y, f"{row['mean']:.3f}", ha="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_clinical_features_overview(output_path: Path) -> None:
    """Plot a compact overview of the clinical inputs used by the models."""
    feature_tiles = [
        ("AGE", "Age", "years"),
        ("SEX", "Sex", "female/male"),
        ("CP", "Chest pain", "type"),
        ("BP", "Resting BP", "mmHg"),
        ("CHOL", "Cholesterol", "mg/dL"),
        ("FBS", "Fasting sugar", ">120 mg/dL"),
        ("ECG", "Resting ECG", "category"),
        ("HR", "Max HR", "stress test"),
        ("EX", "Exercise ang.", "yes/no"),
        ("ST", "Oldpeak", "ST depression"),
        ("SLOPE", "ST slope", "category"),
        ("VES", "Major vessels", "0-3"),
        ("THAL", "Thalassemia", "category"),
    ]

    fig, ax = plt.subplots(figsize=(18, 5.6))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    ax.text(
        0.35,
        5.15,
        "Clinical features in the UCI Heart Disease dataset",
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax.text(
        0.35,
        4.75,
        "Each patient is represented by 13 measurements collected from demographics, labs, ECG, exercise testing, and imaging.",
        fontsize=12,
        color="#4a4a4a",
        ha="left",
        va="top",
    )

    palette = ["#2f6f9f", "#c35f2a", "#4f7f52", "#7a5c99", "#946f2d"]
    tile_w = 1.78
    tile_h = 0.82
    start_x = 0.35
    start_y = 3.85
    gap_x = 0.22
    gap_y = 0.18
    columns = 5

    for idx, (abbr, name, detail) in enumerate(feature_tiles):
        row = idx // columns
        col = idx % columns
        x = start_x + col * (tile_w + gap_x)
        y = start_y - row * (tile_h + gap_y)
        color = palette[idx % len(palette)]

        tile = plt.Rectangle(
            (x, y - tile_h),
            tile_w,
            tile_h,
            linewidth=1.2,
            edgecolor="#d0d5dd",
            facecolor="#ffffff",
        )
        ax.add_patch(tile)

        icon_circle = plt.Circle((x + 0.34, y - 0.41), 0.24, color=color, alpha=0.95)
        ax.add_patch(icon_circle)
        ax.text(
            x + 0.34,
            y - 0.41,
            abbr,
            color="white",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
        )
        ax.text(x + 0.68, y - 0.28, name, fontsize=9.8, fontweight="bold", ha="left", va="center")
        ax.text(x + 0.68, y - 0.55, detail, fontsize=9, color="#5f6368", ha="left", va="center")

    ax.annotate(
        "",
        xy=(11.05, 2.45),
        xytext=(10.25, 2.45),
        arrowprops={"arrowstyle": "->", "linewidth": 2.4, "color": "#2f2f2f"},
    )

    sample_box = plt.Rectangle(
        (11.15, 1.1),
        2.55,
        2.55,
        linewidth=1.4,
        edgecolor="#2f6f9f",
        facecolor="#eef6fb",
    )
    ax.add_patch(sample_box)
    ax.text(12.425, 3.28, "Patient sample", fontsize=15, fontweight="bold", ha="center", va="center")
    ax.text(12.425, 2.88, "13 clinical values", fontsize=11, color="#4a4a4a", ha="center", va="center")

    sample_lines = [
        "age = 63",
        "chest pain = asymptomatic",
        "cholesterol = 233",
        "max heart rate = 150",
        "exercise angina = no",
    ]
    for idx, line in enumerate(sample_lines):
        ax.text(11.45, 2.48 - idx * 0.29, line, fontsize=9.4, color="#252525", ha="left", va="center")

    ax.annotate(
        "",
        xy=(14.55, 2.45),
        xytext=(13.85, 2.45),
        arrowprops={"arrowstyle": "->", "linewidth": 2.4, "color": "#2f2f2f"},
    )

    model_box = plt.Rectangle(
        (14.65, 1.58),
        2.25,
        1.75,
        linewidth=1.4,
        edgecolor="#c35f2a",
        facecolor="#fff3ea",
    )
    ax.add_patch(model_box)
    ax.text(15.775, 2.88, "Model input", fontsize=15, fontweight="bold", ha="center", va="center")
    ax.text(15.775, 2.48, "KNN and MLP", fontsize=11, color="#4a4a4a", ha="center", va="center")
    ax.text(15.775, 2.12, "predict heart disease", fontsize=10, color="#252525", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def print_results(baseline: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Print results summary."""
    print("\nBaseline metrics averaged across repeats:")
    baseline_summary = (
        baseline.groupby("model")[["accuracy", "f1", "roc_auc"]]
        .mean()
        .round(3)
    )
    print(baseline_summary)

    print("\nTop 5 most important features by mean accuracy drop:")
    for model_name in summary["model"].unique():
        model_summary = summary[summary["model"] == model_name].head(5)
        print(f"\n{model_name}")
        for _, row in model_summary.iterrows():
            print(
                f"  {row['removed_feature_label']}: "
                f"{row['accuracy_drop_mean']:.4f} accuracy drop"
            )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    df = load_heart_data(args.data)
    baseline, ablation = run_experiment(
        df=df,
        repeats=args.repeats,
        test_size=args.test_size,
        seed=args.seed,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        validation_size=args.validation_size,
        patience=args.patience,
    )
    summary = summarize_ablation(ablation)

    baseline.to_csv(args.output_dir / "baseline_metrics.csv", index=False)
    ablation.to_csv(args.output_dir / "ablation_results.csv", index=False)
    summary.to_csv(args.output_dir / "feature_importance_summary.csv", index=False)

    plot_clinical_features_overview(
        output_path=args.output_dir / "clinical_features_overview.png",
    )
    plot_baseline_metric(
        baseline,
        metric="accuracy",
        output_path=args.output_dir / "baseline_accuracy.png",
    )
    plot_feature_importance(
        summary,
        metric="accuracy",
        output_path=args.output_dir / "feature_importance_accuracy.png",
    )
    plot_feature_importance(
        summary,
        metric="f1",
        output_path=args.output_dir / "feature_importance_f1.png",
    )

    print_results(baseline, summary)
    print(f"\nSaved outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
