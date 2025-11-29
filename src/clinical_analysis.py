import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    CLASS_ABBREV,
    DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from data_loader import (
    HAM10000Dataset,
    create_stratified_split,
    get_transforms,
    load_metadata,
)
from models import ResNet50Classifier

MALIGNANT_CLASSES = ["mel", "bcc", "akiec"]
BENIGN_CLASSES = ["nv", "bkl", "df", "vasc"]


def get_model_predictions(model, dataloader, device):
    """Get model predictions with probabilities."""
    model.eval()
    all_probs = []
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Getting predictions"):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())
            all_preds.append(preds.cpu().numpy())

    return (
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        np.concatenate(all_preds),
    )


def compute_binary_metrics(y_true_binary, y_prob_malignant, threshold=0.5):
    """Compute sensitivity, specificity, PPV, NPV at a given threshold."""
    y_pred = (y_prob_malignant >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True positive rate
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True negative rate
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive predictive value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative predictive value
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        "threshold": threshold,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "accuracy": accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def find_threshold_for_sensitivity(y_true, y_prob, target_sensitivity):
    """Find threshold that achieves target sensitivity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    # Find threshold where sensitivity (tpr) >= target
    valid_idx = np.where(tpr >= target_sensitivity)[0]
    if len(valid_idx) == 0:
        return thresholds[0], tpr[0]

    # Get the highest threshold (most specific) that achieves target sensitivity
    idx = valid_idx[-1]
    return thresholds[idx], tpr[idx]


def binary_clinical_analysis(y_true_multiclass, y_probs, save_dir):
    """
    Perform binary malignant vs benign analysis with clinical operating points.
    """
    print("\n" + "=" * 60)
    print("BINARY CLASSIFICATION ANALYSIS: Malignant vs Benign")
    print("=" * 60)

    # Map multiclass labels to binary
    label_to_class = {i: cls for i, cls in enumerate(CLASS_ABBREV)}

    # Create binary labels (1 = malignant, 0 = benign)
    y_true_binary = np.array(
        [
            1 if label_to_class[label] in MALIGNANT_CLASSES else 0
            for label in y_true_multiclass
        ]
    )

    # Sum probabilities for malignant classes
    malignant_indices = [CLASS_ABBREV.index(cls) for cls in MALIGNANT_CLASSES]
    y_prob_malignant = y_probs[:, malignant_indices].sum(axis=1)

    # Print class distribution
    n_malignant = y_true_binary.sum()
    n_benign = len(y_true_binary) - n_malignant
    print(f"\nClass distribution:")
    print(
        f"  Malignant (mel, bcc, akiec): {n_malignant} ({100 * n_malignant / len(y_true_binary):.1f}%)"
    )
    print(
        f"  Benign (nv, bkl, df, vasc): {n_benign} ({100 * n_benign / len(y_true_binary):.1f}%)"
    )

    fpr, tpr, thresholds = roc_curve(y_true_binary, y_prob_malignant)
    roc_auc = auc(fpr, tpr)

    precision, recall, pr_thresholds = precision_recall_curve(
        y_true_binary, y_prob_malignant
    )
    pr_auc = auc(recall, precision)

    print("Overall Performance:")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC: {pr_auc:.4f}")

    print("\n" + "-" * 60)
    print("CLINICAL OPERATING POINTS")
    print("-" * 60)

    clinical_results = []

    metrics_50 = compute_binary_metrics(y_true_binary, y_prob_malignant, 0.5)
    clinical_results.append(metrics_50)
    print("At threshold = 0.50 (default):")
    print(f"  Sensitivity: {metrics_50['sensitivity']:.3f}")
    print(f"  Specificity: {metrics_50['specificity']:.3f}")
    print(f"  PPV: {metrics_50['ppv']:.3f}")
    print(f"  NPV: {metrics_50['npv']:.3f}")

    # High sensitivity operating points
    for target_sens in [0.90, 0.95, 0.99]:
        thresh, actual_sens = find_threshold_for_sensitivity(
            y_true_binary, y_prob_malignant, target_sens
        )
        metrics = compute_binary_metrics(y_true_binary, y_prob_malignant, thresh)
        clinical_results.append(metrics)

        print(f"At {int(target_sens * 100)}% sensitivity (threshold = {thresh:.3f}):")
        print(f"  Sensitivity: {metrics['sensitivity']:.3f}")
        print(f"  Specificity: {metrics['specificity']:.3f}")
        print(f"  PPV: {metrics['ppv']:.3f}")
        print(f"  NPV: {metrics['npv']:.3f}")
        print(f"  False Positives: {metrics['fp']} (benign lesions flagged)")
        print(f"  False Negatives: {metrics['fn']} (malignant lesions missed)")

    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    metrics_optimal = compute_binary_metrics(
        y_true_binary, y_prob_malignant, optimal_threshold
    )
    clinical_results.append(metrics_optimal)

    print(f"\nAt Youden's optimal threshold = {optimal_threshold:.3f}:")
    print(f"  Sensitivity: {metrics_optimal['sensitivity']:.3f}")
    print(f"  Specificity: {metrics_optimal['specificity']:.3f}")
    print(f"  Youden's J: {j_scores[optimal_idx]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]
    ax1.plot(fpr, tpr, "b-", linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

    for result in clinical_results:
        sens, spec = result["sensitivity"], result["specificity"]
        ax1.scatter(1 - spec, sens, s=100, zorder=5)
        ax1.annotate(
            f"Sens={sens:.2f}\nSpec={spec:.2f}",
            (1 - spec + 0.02, sens - 0.05),
            fontsize=8,
        )

    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax1.set_title("ROC Curve: Malignant vs Benign Classification", fontsize=14)
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])

    ax2 = axes[1]
    ax2.plot(
        recall, precision, "g-", linewidth=2, label=f"PR Curve (AUC = {pr_auc:.3f})"
    )
    baseline = n_malignant / len(y_true_binary)
    ax2.axhline(
        y=baseline, color="k", linestyle="--", label=f"Baseline ({baseline:.3f})"
    )

    ax2.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax2.set_ylabel("Precision (PPV)", fontsize=12)
    ax2.set_title("Precision-Recall Curve: Malignant vs Benign", fontsize=14)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    save_path = os.path.join(save_dir, "binary_roc_pr_curves.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved ROC/PR curves to {save_path}")

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "clinical_results": clinical_results,
        "optimal_threshold": optimal_threshold,
        "y_true_binary": y_true_binary,
        "y_prob_malignant": y_prob_malignant,
    }


def plot_calibration_curves(
    y_true_binary, y_prob_malignant, y_true_multiclass, y_probs, save_dir
):
    """
    Generate calibration plots showing how well predicted probabilities match actual outcomes.
    """
    print("\n" + "=" * 60)
    print("CALIBRATION ANALYSIS")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]

    prob_true, prob_pred = calibration_curve(
        y_true_binary, y_prob_malignant, n_bins=10, strategy="uniform"
    )

    brier = brier_score_loss(y_true_binary, y_prob_malignant)

    ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    ax1.plot(
        prob_pred,
        prob_true,
        "bo-",
        linewidth=2,
        markersize=8,
        label=f"Model (Brier = {brier:.4f})",
    )

    ax1_hist = ax1.twinx()
    ax1_hist.hist(
        y_prob_malignant,
        bins=20,
        alpha=0.3,
        color="gray",
        label="Prediction distribution",
    )
    ax1_hist.set_ylabel("Count", fontsize=10, color="gray")
    ax1_hist.tick_params(axis="y", labelcolor="gray")

    ax1.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax1.set_ylabel("Fraction of Positives", fontsize=12)
    ax1.set_title("Calibration Plot: Malignant vs Benign", fontsize=14)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])

    print("Binary Calibration:")
    print(f"  Brier Score: {brier:.4f} (lower is better, 0 = perfect)")

    ax2 = axes[1]

    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    max_probs = y_probs.max(axis=1)
    y_pred_multiclass = y_probs.argmax(axis=1)
    correct = (y_pred_multiclass == y_true_multiclass).astype(float)

    for i in range(n_bins):
        in_bin = (max_probs > bin_boundaries[i]) & (max_probs <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            bin_acc = correct[in_bin].mean()
            bin_conf = max_probs[in_bin].mean()
            bin_count = in_bin.sum()
            bin_accuracies.append(bin_acc)
            bin_confidences.append(bin_conf)
            bin_counts.append(bin_count)

    bin_confidences = np.array(bin_confidences)
    bin_accuracies = np.array(bin_accuracies)
    bin_counts = np.array(bin_counts)

    weights = bin_counts / bin_counts.sum()
    ece = np.sum(weights * np.abs(bin_confidences - bin_accuracies))

    width = 0.08
    ax2.bar(
        bin_confidences - width / 2,
        bin_accuracies,
        width=width,
        alpha=0.7,
        color="steelblue",
        edgecolor="black",
        label="Model accuracy",
    )
    ax2.bar(
        bin_confidences + width / 2,
        bin_confidences,
        width=width,
        alpha=0.7,
        color="coral",
        edgecolor="black",
        label="Average confidence",
    )

    ax2.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    ax2.set_xlabel("Confidence (max probability)", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title(f"Reliability Diagram (7-class)\nECE = {ece:.4f}", fontsize=14)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.02])

    print("Multiclass Calibration:")
    print(f"  Expected Calibration Error (ECE): {ece:.4f}")

    plt.tight_layout()
    save_path = os.path.join(save_dir, "calibration_plots.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved calibration plots to {save_path}")

    return {"brier_score": brier, "ece": ece}


def fairness_analysis(test_df, y_true_multiclass, y_probs, y_preds, save_dir):
    """
    Perform fairness analysis across demographic groups (sex, age).
    """
    print("\n" + "=" * 60)
    print("FAIRNESS ANALYSIS")
    print("=" * 60)

    test_df = test_df.reset_index(drop=True).copy()
    test_df["y_true"] = y_true_multiclass
    test_df["y_pred"] = y_preds
    test_df["correct"] = (test_df["y_true"] == test_df["y_pred"]).astype(int)

    label_to_class = {i: cls for i, cls in enumerate(CLASS_ABBREV)}
    test_df["true_malignant"] = test_df["y_true"].apply(
        lambda x: 1 if label_to_class[x] in MALIGNANT_CLASSES else 0
    )

    malignant_indices = [CLASS_ABBREV.index(cls) for cls in MALIGNANT_CLASSES]
    test_df["prob_malignant"] = y_probs[:, malignant_indices].sum(axis=1)
    test_df["pred_malignant"] = (test_df["prob_malignant"] >= 0.5).astype(int)

    test_df["age_group"] = pd.cut(
        test_df["age"].fillna(test_df["age"].median()),
        bins=[0, 40, 60, 100],
        labels=["<40", "40-60", ">60"],
    )

    results = {}

    print("\n" + "-" * 50)
    print("Sex-Based Performance")
    print("-" * 50)

    sex_results = {}
    for sex in ["male", "female"]:
        subset = test_df[test_df["sex"] == sex]
        if len(subset) < 10:
            continue

        accuracy = subset["correct"].mean()

        y_true_bin = subset["true_malignant"].values
        y_pred_bin = subset["pred_malignant"].values
        y_prob_bin = subset["prob_malignant"].values

        if len(np.unique(y_true_bin)) > 1:
            fpr, tpr, _ = roc_curve(y_true_bin, y_prob_bin)
            binary_auc = auc(fpr, tpr)
        else:
            binary_auc = np.nan

        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

        sex_results[sex] = {
            "n": len(subset),
            "accuracy": accuracy,
            "binary_auc": binary_auc,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "n_malignant": y_true_bin.sum(),
            "n_benign": len(y_true_bin) - y_true_bin.sum(),
        }

        print(f"\n{sex.upper()} (n={len(subset)}):")
        print(f"  7-class Accuracy: {accuracy:.3f}")
        print(f"  Binary AUC: {binary_auc:.3f}")
        print(f"  Sensitivity: {sensitivity:.3f}")
        print(f"  Specificity: {specificity:.3f}")

    results["sex"] = sex_results

    if "male" in sex_results and "female" in sex_results:
        acc_disparity = abs(
            sex_results["male"]["accuracy"] - sex_results["female"]["accuracy"]
        )
        sens_disparity = abs(
            sex_results["male"]["sensitivity"] - sex_results["female"]["sensitivity"]
        )
        print("Sex Disparity:")
        print(f"  Accuracy gap: {acc_disparity:.3f}")
        print(f"  Sensitivity gap: {sens_disparity:.3f}")

    print("\n" + "-" * 50)
    print("Age-Based Performance")
    print("-" * 50)

    age_results = {}
    for age_group in ["<40", "40-60", ">60"]:
        subset = test_df[test_df["age_group"] == age_group]
        if len(subset) < 10:
            continue

        accuracy = subset["correct"].mean()

        y_true_bin = subset["true_malignant"].values
        y_pred_bin = subset["pred_malignant"].values
        y_prob_bin = subset["prob_malignant"].values

        if len(np.unique(y_true_bin)) > 1:
            fpr, tpr, _ = roc_curve(y_true_bin, y_prob_bin)
            binary_auc = auc(fpr, tpr)
        else:
            binary_auc = np.nan

        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

        age_results[age_group] = {
            "n": len(subset),
            "accuracy": accuracy,
            "binary_auc": binary_auc,
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

        print(f"\nAge {age_group} (n={len(subset)}):")
        print(f"  7-class Accuracy: {accuracy:.3f}")
        print(f"  Binary AUC: {binary_auc:.3f}")
        print(f"  Sensitivity: {sensitivity:.3f}")
        print(f"  Specificity: {specificity:.3f}")

    results["age"] = age_results

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    ax1 = axes[0, 0]
    sexes = list(sex_results.keys())
    accuracies = [sex_results[s]["accuracy"] for s in sexes]
    counts = [sex_results[s]["n"] for s in sexes]

    bars = ax1.bar(sexes, accuracies, color=["steelblue", "coral"], edgecolor="black")
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("Classification Accuracy by Sex", fontsize=14)
    ax1.set_ylim([0, 1])
    for bar, acc, n in zip(bars, accuracies, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.3f}\n(n={n})",
            ha="center",
            fontsize=10,
        )
    ax1.axhline(
        y=test_df["correct"].mean(),
        color="k",
        linestyle="--",
        label=f"Overall: {test_df['correct'].mean():.3f}",
    )
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2 = axes[0, 1]
    x = np.arange(len(sexes))
    width = 0.35
    sens_vals = [sex_results[s]["sensitivity"] for s in sexes]
    spec_vals = [sex_results[s]["specificity"] for s in sexes]

    ax2.bar(
        x - width / 2,
        sens_vals,
        width,
        label="Sensitivity",
        color="forestgreen",
        edgecolor="black",
    )
    ax2.bar(
        x + width / 2,
        spec_vals,
        width,
        label="Specificity",
        color="mediumpurple",
        edgecolor="black",
    )
    ax2.set_ylabel("Score", fontsize=12)
    ax2.set_title("Binary Sens/Spec by Sex", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sexes)
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    ax3 = axes[1, 0]
    ages = list(age_results.keys())
    accuracies_age = [age_results[a]["accuracy"] for a in ages]
    counts_age = [age_results[a]["n"] for a in ages]

    bars = ax3.bar(
        ages,
        accuracies_age,
        color=["lightcoral", "lightgreen", "lightskyblue"],
        edgecolor="black",
    )
    ax3.set_ylabel("Accuracy", fontsize=12)
    ax3.set_xlabel("Age Group", fontsize=12)
    ax3.set_title("Classification Accuracy by Age Group", fontsize=14)
    ax3.set_ylim([0, 1])
    for bar, acc, n in zip(bars, accuracies_age, counts_age):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.3f}\n(n={n})",
            ha="center",
            fontsize=10,
        )
    ax3.axhline(
        y=test_df["correct"].mean(),
        color="k",
        linestyle="--",
        label=f"Overall: {test_df['correct'].mean():.3f}",
    )
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    ax4 = axes[1, 1]
    x = np.arange(len(ages))
    sens_age = [age_results[a]["sensitivity"] for a in ages]
    spec_age = [age_results[a]["specificity"] for a in ages]

    ax4.bar(
        x - width / 2,
        sens_age,
        width,
        label="Sensitivity",
        color="forestgreen",
        edgecolor="black",
    )
    ax4.bar(
        x + width / 2,
        spec_age,
        width,
        label="Specificity",
        color="mediumpurple",
        edgecolor="black",
    )
    ax4.set_ylabel("Score", fontsize=12)
    ax4.set_xlabel("Age Group", fontsize=12)
    ax4.set_title("Binary Sens/Spec by Age Group", fontsize=14)
    ax4.set_xticks(x)
    ax4.set_xticklabels(ages)
    ax4.set_ylim([0, 1])
    ax4.legend()
    ax4.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "fairness_analysis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved fairness analysis plots to {save_path}")

    return results


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    print("\nLoading data...")
    df = load_metadata()
    train_df, val_df, test_df = create_stratified_split(df)

    test_dataset = HAM10000Dataset(
        test_df, DATA_DIR, transform=get_transforms(train=False)
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    print("\nLoading model...")
    model = ResNet50Classifier(num_classes=7).to(device)
    model_path = os.path.join(MODELS_DIR, "resnet50_best.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))

    print("\nGenerating predictions...")
    y_probs, y_true, y_preds = get_model_predictions(model, test_loader, device)

    binary_results = binary_clinical_analysis(y_true, y_probs, FIGURES_DIR)

    calibration_results = plot_calibration_curves(
        binary_results["y_true_binary"],
        binary_results["y_prob_malignant"],
        y_true,
        y_probs,
        FIGURES_DIR,
    )

    fairness_results = fairness_analysis(test_df, y_true, y_probs, y_preds, FIGURES_DIR)

    import json

    def convert_to_serializable(obj):
        """Convert numpy types to Python native types."""
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(v) for v in obj]
        return obj

    results_summary = {
        "binary_classification": {
            "roc_auc": float(binary_results["roc_auc"]),
            "pr_auc": float(binary_results["pr_auc"]),
            "optimal_threshold": float(binary_results["optimal_threshold"]),
            "clinical_operating_points": [
                convert_to_serializable(r) for r in binary_results["clinical_results"]
            ],
        },
        "calibration": {
            "brier_score": float(calibration_results["brier_score"]),
            "expected_calibration_error": float(calibration_results["ece"]),
        },
        "fairness": convert_to_serializable(fairness_results),
    }

    results_path = os.path.join(OUTPUTS_DIR, "clinical_analysis_results.json")
    with open(results_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nSaved analysis results to {results_path}")

    print("\n" + "=" * 60)
    print("CLINICAL ANALYSIS COMPLETE")
    print("=" * 60)

    return results_summary


if __name__ == "__main__":
    main()
