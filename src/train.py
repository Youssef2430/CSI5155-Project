import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

warnings.filterwarnings("ignore")

from config import (
    CLASS_ABBREV,
    FIGURES_DIR,
    FINAL_EPOCHS,
    FINAL_LR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from data_loader import (
    DATA_DIR,
    HAM10000Dataset,
    create_data_loaders,
    create_stratified_split,
    get_transforms,
    load_metadata,
    plot_class_distribution,
    plot_metadata_distributions,
    plot_sample_images,
)
from models import LogisticRegressionBaseline, count_parameters, get_model

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(
            {"loss": f"{loss.item():.4f}", "acc": f"{100.0 * correct / total:.2f}%"}
        )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100.0 * correct / total

    return (
        epoch_loss,
        epoch_acc,
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
    )


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs,
    save_path=None,
    early_stopping=None,
):
    """Full training loop with validation."""

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, _, _, _ = validate(model, val_loader, criterion, device)

        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.6f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            if save_path:
                torch.save(best_model_state, save_path)
                print(f"Saved best model with val acc: {best_val_acc:.2f}%")

        if early_stopping:
            early_stopping(val_loss)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history, best_val_acc


def evaluate_model(model, test_loader, device, class_names=None):
    """Comprehensive evaluation of the model on test set."""

    if class_names is None:
        class_names = CLASS_ABBREV

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    metrics = calculate_metrics(all_labels, all_preds, all_probs, class_names)

    return metrics, all_preds, all_labels, all_probs


def calculate_metrics(y_true, y_pred, y_probs, class_names):
    """Calculate comprehensive evaluation metrics."""

    metrics = {}

    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision_macro"] = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics["precision_weighted"] = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics["recall_macro"] = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics["recall_weighted"] = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics["precision_per_class"] = precision_score(
        y_true, y_pred, average=None, zero_division=0
    )
    metrics["recall_per_class"] = recall_score(
        y_true, y_pred, average=None, zero_division=0
    )
    metrics["f1_per_class"] = f1_score(y_true, y_pred, average=None, zero_division=0)

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred)

    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    if y_probs is not None:
        try:
            metrics["roc_auc_macro"] = roc_auc_score(
                y_true_bin, y_probs, average="macro", multi_class="ovr"
            )
            metrics["roc_auc_weighted"] = roc_auc_score(
                y_true_bin, y_probs, average="weighted", multi_class="ovr"
            )

            metrics["roc_auc_per_class"] = []
            for i in range(n_classes):
                try:
                    auc_score = roc_auc_score(y_true_bin[:, i], y_probs[:, i])
                    metrics["roc_auc_per_class"].append(auc_score)
                except:
                    metrics["roc_auc_per_class"].append(0.0)
        except Exception as e:
            print(f"Warning: Could not compute ROC-AUC: {e}")
            metrics["roc_auc_macro"] = 0.0
            metrics["roc_auc_weighted"] = 0.0
            metrics["roc_auc_per_class"] = [0.0] * n_classes

    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )

    return metrics


def plot_training_history(history, save_path=None):
    """Plot training and validation curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training and Validation Loss", fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[1].plot(history["val_acc"], label="Val Accuracy", linewidth=2)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy (%)", fontsize=12)
    axes[1].set_title("Training and Validation Accuracy", fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved training history to {save_path}")

    plt.close()


def plot_confusion_matrix(cm, class_names, save_path=None, title="Confusion Matrix"):
    """Plot confusion matrix heatmap."""
    plt.figure(figsize=(10, 8))

    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title(title, fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved confusion matrix to {save_path}")

    plt.close()


def plot_roc_curves(y_true, y_probs, class_names, save_path=None):
    """Plot ROC curves for each class."""
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))

    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{class_name.upper()} (AUC = {roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves for Multi-class Classification", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved ROC curves to {save_path}")

    plt.close()


def plot_per_class_metrics(metrics, class_names, save_path=None):
    """Plot per-class precision, recall, and F1-score."""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(class_names))
    width = 0.25

    precision = metrics["precision_per_class"]
    recall = metrics["recall_per_class"]
    f1 = metrics["f1_per_class"]

    bars1 = ax.bar(x - width, precision, width, label="Precision", color="steelblue")
    bars2 = ax.bar(x, recall, width, label="Recall", color="coral")
    bars3 = ax.bar(x + width, f1, width, label="F1-Score", color="seagreen")

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Performance Metrics", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in class_names], rotation=45, ha="right")
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved per-class metrics to {save_path}")

    plt.close()


def hyperparameter_tuning(
    train_loader, val_loader, device, learning_rates, batch_sizes=None
):
    """Simple grid search for hyperparameter tuning."""

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING")
    print("=" * 60)

    best_val_acc = 0.0
    best_params = {}
    results = []

    for lr in learning_rates:
        print(f"\nTesting learning rate: {lr}")

        model = get_model("resnet50", num_classes=7, pretrained=True)
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

        tuning_epochs = 5

        history, val_acc = train_model(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            scheduler=None,
            device=device,
            num_epochs=tuning_epochs,
        )

        results.append(
            {
                "learning_rate": lr,
                "val_acc": val_acc,
                "final_train_loss": history["train_loss"][-1],
                "final_val_loss": history["val_loss"][-1],
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = {"learning_rate": lr}

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("\n" + "-" * 60)
    print("Hyperparameter Tuning Results:")
    for r in results:
        print(f"  LR: {r['learning_rate']:.0e} -> Val Acc: {r['val_acc']:.2f}%")
    print(f"\nBest parameters: {best_params}")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    return best_params, results


def train_baseline_model(train_df, test_df, device):
    """Train and evaluate the logistic regression baseline."""

    print("\n" + "=" * 60)
    print("TRAINING BASELINE MODEL (Logistic Regression)")
    print("=" * 60)

    from torchvision import transforms

    simple_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),  # Smaller size for baseline
            transforms.ToTensor(),
        ]
    )

    train_dataset = HAM10000Dataset(train_df, DATA_DIR, transform=simple_transform)
    test_dataset = HAM10000Dataset(test_df, DATA_DIR, transform=simple_transform)

    print("Extracting training features...")
    train_images = []
    train_labels = []
    for i in tqdm(range(len(train_dataset))):
        img, label = train_dataset[i]
        train_images.append(img.numpy())
        train_labels.append(label)

    print("Extracting test features...")
    test_images = []
    test_labels = []
    for i in tqdm(range(len(test_dataset))):
        img, label = test_dataset[i]
        test_images.append(img.numpy())
        test_labels.append(label)

    train_labels = np.array(train_labels)
    test_labels = np.array(test_labels)

    print("Training logistic regression...")
    baseline = LogisticRegressionBaseline(max_iter=2000)
    baseline.fit(train_images, train_labels)

    print("Evaluating baseline...")
    pred_labels = baseline.predict(test_images)
    pred_probs = baseline.predict_proba(test_images)

    metrics = calculate_metrics(test_labels, pred_labels, pred_probs, CLASS_ABBREV)

    print("Baseline Results:")
    print(f"  Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision (macro): {metrics['precision_macro'] * 100:.2f}%")
    print(f"  Recall (macro): {metrics['recall_macro'] * 100:.2f}%")
    print(f"  F1 Score (macro): {metrics['f1_macro'] * 100:.2f}%")

    return metrics, pred_labels, test_labels, pred_probs


def main():
    """Main training pipeline."""

    print("=" * 60)
    print("SKIN LESION CLASSIFICATION PROJECT")
    print("Deep Learning for Early Detection of Melanoma")
    print("=" * 60)

    device = get_device()
    print(f"\nUsing device: {device}")

    print("\n" + "=" * 60)
    print("DATA LOADING AND PREPROCESSING")
    print("=" * 60)

    df = load_metadata()
    train_df, val_df, test_df = create_stratified_split(df)

    split_info = {
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "train_class_distribution": train_df["dx"].value_counts().to_dict(),
        "val_class_distribution": val_df["dx"].value_counts().to_dict(),
        "test_class_distribution": test_df["dx"].value_counts().to_dict(),
    }
    with open(os.path.join(OUTPUTS_DIR, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    print("\nGenerating data visualizations...")
    plot_class_distribution(df, os.path.join(FIGURES_DIR, "class_distribution.png"))
    plot_sample_images(df, os.path.join(FIGURES_DIR, "sample_images.png"))
    plot_metadata_distributions(df, FIGURES_DIR)

    train_loader, val_loader, test_loader = create_data_loaders(
        train_df, val_df, test_df, use_weighted_sampling=True
    )

    baseline_metrics, baseline_preds, baseline_labels, baseline_probs = (
        train_baseline_model(train_df, test_df, device)
    )

    plot_confusion_matrix(
        baseline_metrics["confusion_matrix"],
        CLASS_ABBREV,
        os.path.join(FIGURES_DIR, "baseline_confusion_matrix.png"),
        title="Baseline (Logistic Regression) Confusion Matrix",
    )

    learning_rates = [1e-5, 1e-4, 1e-3]
    best_params, tuning_results = hyperparameter_tuning(
        train_loader, val_loader, device, learning_rates
    )

    with open(os.path.join(OUTPUTS_DIR, "tuning_results.json"), "w") as f:
        json.dump(tuning_results, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING FINAL RESNET-50 MODEL")
    print("=" * 60)

    best_lr = best_params.get("learning_rate", FINAL_LR)
    model = get_model("resnet50", num_classes=7, pretrained=True)
    model = model.to(device)

    print(f"Model parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_lr, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)

    model_save_path = os.path.join(MODELS_DIR, "resnet50_best.pth")
    history, best_val_acc = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        FINAL_EPOCHS,
        model_save_path,
        early_stopping,
    )

    plot_training_history(history, os.path.join(FIGURES_DIR, "training_history.png"))

    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    model.load_state_dict(torch.load(model_save_path, map_location=device))

    test_metrics, test_preds, test_labels, test_probs = evaluate_model(
        model, test_loader, device, CLASS_ABBREV
    )

    print("\n" + "-" * 60)
    print("RESNET-50 FINAL RESULTS:")
    print("-" * 60)
    print(f"Accuracy: {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (macro): {test_metrics['precision_macro'] * 100:.2f}%")
    print(f"Precision (weighted): {test_metrics['precision_weighted'] * 100:.2f}%")
    print(f"Recall (macro): {test_metrics['recall_macro'] * 100:.2f}%")
    print(f"Recall (weighted): {test_metrics['recall_weighted'] * 100:.2f}%")
    print(f"F1 Score (macro): {test_metrics['f1_macro'] * 100:.2f}%")
    print(f"F1 Score (weighted): {test_metrics['f1_weighted'] * 100:.2f}%")
    print(f"ROC-AUC (macro): {test_metrics['roc_auc_macro']:.4f}")
    print(f"ROC-AUC (weighted): {test_metrics['roc_auc_weighted']:.4f}")

    print("\nClassification Report:")
    print(test_metrics["classification_report"])

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        CLASS_ABBREV,
        os.path.join(FIGURES_DIR, "resnet50_confusion_matrix.png"),
        title="ResNet-50 Confusion Matrix",
    )

    plot_roc_curves(
        test_labels,
        test_probs,
        CLASS_ABBREV,
        os.path.join(FIGURES_DIR, "roc_curves.png"),
    )

    plot_per_class_metrics(
        test_metrics, CLASS_ABBREV, os.path.join(FIGURES_DIR, "per_class_metrics.png")
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    comparison = {
        "Model": ["Logistic Regression (Baseline)", "ResNet-50 (Fine-tuned)"],
        "Accuracy": [
            f"{baseline_metrics['accuracy'] * 100:.2f}%",
            f"{test_metrics['accuracy'] * 100:.2f}%",
        ],
        "Precision (macro)": [
            f"{baseline_metrics['precision_macro'] * 100:.2f}%",
            f"{test_metrics['precision_macro'] * 100:.2f}%",
        ],
        "Recall (macro)": [
            f"{baseline_metrics['recall_macro'] * 100:.2f}%",
            f"{test_metrics['recall_macro'] * 100:.2f}%",
        ],
        "F1 (macro)": [
            f"{baseline_metrics['f1_macro'] * 100:.2f}%",
            f"{test_metrics['f1_macro'] * 100:.2f}%",
        ],
        "ROC-AUC (macro)": [
            f"{baseline_metrics['roc_auc_macro']:.4f}",
            f"{test_metrics['roc_auc_macro']:.4f}",
        ],
    }

    comparison_df = pd.DataFrame(comparison)
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)

    all_results = {
        "baseline": {
            "accuracy": float(baseline_metrics["accuracy"]),
            "precision_macro": float(baseline_metrics["precision_macro"]),
            "recall_macro": float(baseline_metrics["recall_macro"]),
            "f1_macro": float(baseline_metrics["f1_macro"]),
            "roc_auc_macro": float(baseline_metrics["roc_auc_macro"]),
        },
        "resnet50": {
            "accuracy": float(test_metrics["accuracy"]),
            "precision_macro": float(test_metrics["precision_macro"]),
            "precision_weighted": float(test_metrics["precision_weighted"]),
            "recall_macro": float(test_metrics["recall_macro"]),
            "recall_weighted": float(test_metrics["recall_weighted"]),
            "f1_macro": float(test_metrics["f1_macro"]),
            "f1_weighted": float(test_metrics["f1_weighted"]),
            "roc_auc_macro": float(test_metrics["roc_auc_macro"]),
            "roc_auc_weighted": float(test_metrics["roc_auc_weighted"]),
            "per_class_f1": {
                cls: float(f1)
                for cls, f1 in zip(CLASS_ABBREV, test_metrics["f1_per_class"])
            },
            "per_class_roc_auc": {
                cls: float(auc)
                for cls, auc in zip(CLASS_ABBREV, test_metrics["roc_auc_per_class"])
            },
        },
        "training_history": {
            "final_train_loss": float(history["train_loss"][-1]),
            "final_val_loss": float(history["val_loss"][-1]),
            "final_train_acc": float(history["train_acc"][-1]),
            "final_val_acc": float(history["val_acc"][-1]),
            "best_val_acc": float(best_val_acc),
        },
        "hyperparameters": {
            "learning_rate": best_lr,
            "epochs": FINAL_EPOCHS,
            "batch_size": 32,
            "optimizer": "Adam",
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
        },
    }

    with open(os.path.join(OUTPUTS_DIR, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Results saved to: {OUTPUTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Model saved to: {model_save_path}")

    return all_results


if __name__ == "__main__":
    results = main()
