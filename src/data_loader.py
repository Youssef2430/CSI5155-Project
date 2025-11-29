import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from config import (
    BATCH_SIZE,
    CLASS_ABBREV,
    DATA_DIR,
    FIGURES_DIR,
    IMAGE_SIZE,
    METADATA_PATH,
    NUM_WORKERS,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
)


class HAM10000Dataset(Dataset):
    def __init__(self, df, data_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform
        self.label_map = {label: idx for idx, label in enumerate(CLASS_ABBREV)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir, f"{row['image_id']}.jpg")
        image = Image.open(img_path).convert("RGB")
        label = self.label_map[row["dx"]]

        if self.transform:
            image = self.transform(image)

        return image, label


def load_metadata():
    """Load and preprocess the HAM10000 metadata."""
    df = pd.read_csv(METADATA_PATH)

    # Print dataset statistics
    print("=" * 60)
    print("HAM10000 Dataset Statistics")
    print("=" * 60)
    print(f"Total images: {len(df)}")
    print(f"Unique lesions: {df['lesion_id'].nunique()}")
    print("Class distribution:")
    class_counts = df["dx"].value_counts()
    for cls, count in class_counts.items():
        print(f"  {cls}: {count} ({100 * count / len(df):.1f}%)")

    print("Age statistics:")
    print(f"  Mean: {df['age'].mean():.1f}")
    print(f"  Min: {df['age'].min()}")
    print(f"  Max: {df['age'].max()}")
    print(f"  Missing: {df['age'].isna().sum()}")

    print("Sex distribution:")
    print(df["sex"].value_counts())

    print("Sex distribution:")
    print(df["sex"].value_counts())

    print("Sex distribution:")
    print(df["sex"].value_counts())

    print("Localization distribution:")
    print(df["localization"].value_counts())

    print("Diagnosis type distribution:")
    print(df["dx_type"].value_counts())

    return df


def get_transforms(train=True):
    """Get data transforms for training or validation/test."""
    if train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


def create_stratified_split(df):
    """
    Create stratified train/val/test split based on lesion_id to prevent data leakage.
    Images from the same lesion should be in the same split.
    """
    np.random.seed(RANDOM_SEED)

    # Get unique lesions with their diagnoses
    lesion_df = df.groupby("lesion_id").first().reset_index()

    # First split: train+val vs test
    train_val_lesions, test_lesions = train_test_split(
        lesion_df["lesion_id"].values,
        test_size=0.1,
        stratify=lesion_df["dx"].values,
        random_state=RANDOM_SEED,
    )

    # Second split: train vs val
    train_val_df = lesion_df[lesion_df["lesion_id"].isin(train_val_lesions)]
    train_lesions, val_lesions = train_test_split(
        train_val_df["lesion_id"].values,
        test_size=0.111,  # 0.111 of 0.9 ≈ 0.1 of total
        stratify=train_val_df["dx"].values,
        random_state=RANDOM_SEED,
    )

    # Map lesions back to images
    train_df = df[df["lesion_id"].isin(train_lesions)]
    val_df = df[df["lesion_id"].isin(val_lesions)]
    test_df = df[df["lesion_id"].isin(test_lesions)]

    print("Data split:")
    print(f"  Train: {len(train_df)} images ({100 * len(train_df) / len(df):.1f}%)")
    print(f"  Val: {len(val_df)} images ({100 * len(val_df) / len(df):.1f}%)")
    print(f"  Test: {len(test_df)} images ({100 * len(test_df) / len(df):.1f}%)")

    return train_df, val_df, test_df


def get_class_weights(df):
    """Calculate class weights for handling imbalance."""
    class_counts = df["dx"].value_counts()
    total = len(df)
    weights = {cls: total / count for cls, count in class_counts.items()}
    # Normalize weights
    max_weight = max(weights.values())
    weights = {cls: w / max_weight for cls, w in weights.items()}
    return weights


def get_sample_weights(df):
    """Get sample weights for WeightedRandomSampler."""
    class_weights = get_class_weights(df)
    label_map = {label: idx for idx, label in enumerate(CLASS_ABBREV)}

    sample_weights = []
    for _, row in df.iterrows():
        sample_weights.append(class_weights[row["dx"]])

    return torch.DoubleTensor(sample_weights)


def create_data_loaders(train_df, val_df, test_df, use_weighted_sampling=True):
    """Create PyTorch DataLoaders with optional weighted sampling for training."""

    # Create datasets
    train_dataset = HAM10000Dataset(
        train_df, DATA_DIR, transform=get_transforms(train=True)
    )
    val_dataset = HAM10000Dataset(
        val_df, DATA_DIR, transform=get_transforms(train=False)
    )
    test_dataset = HAM10000Dataset(
        test_df, DATA_DIR, transform=get_transforms(train=False)
    )

    # Create weighted sampler for training
    if use_weighted_sampling:
        sample_weights = get_sample_weights(train_df)
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(sample_weights), replacement=True
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def plot_class_distribution(df, save_path=None):
    """Plot and save class distribution."""
    plt.figure(figsize=(12, 6))

    class_counts = df["dx"].value_counts()
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))

    bars = plt.bar(
        class_counts.index, class_counts.values, color=colors, edgecolor="black"
    )
    plt.xlabel("Skin Lesion Type", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.title("Class Distribution in HAM10000 Dataset", fontsize=14)
    plt.xticks(rotation=45, ha="right")

    # Add value labels on bars
    for bar, count in zip(bars, class_counts.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{count}\n({100 * count / len(df):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved class distribution plot to {save_path}")

    plt.close()


def plot_sample_images(df, save_path=None):
    """Plot sample images from each class."""
    fig, axes = plt.subplots(2, 7, figsize=(20, 6))

    for idx, cls in enumerate(CLASS_ABBREV):
        cls_df = df[df["dx"] == cls].sample(
            n=min(2, len(df[df["dx"] == cls])), random_state=RANDOM_SEED
        )

        for row_idx, (_, row) in enumerate(cls_df.iterrows()):
            if row_idx >= 2:
                break
            img_path = os.path.join(DATA_DIR, f"{row['image_id']}.jpg")
            img = Image.open(img_path)
            axes[row_idx, idx].imshow(img)
            axes[row_idx, idx].axis("off")
            if row_idx == 0:
                axes[row_idx, idx].set_title(
                    cls.upper(), fontsize=12, fontweight="bold"
                )

    plt.suptitle("Sample Images from Each Class", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved sample images to {save_path}")

    plt.close()


def plot_metadata_distributions(df, save_dir):
    """Plot distributions of metadata features."""

    # Age distribution
    plt.figure(figsize=(10, 6))
    df["age"].dropna().hist(bins=30, edgecolor="black", alpha=0.7)
    plt.xlabel("Age", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Age Distribution of Patients", fontsize=14)
    plt.savefig(
        os.path.join(save_dir, "age_distribution.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    # Sex distribution
    plt.figure(figsize=(8, 6))
    sex_counts = df["sex"].value_counts()
    plt.pie(
        sex_counts.values,
        labels=sex_counts.index,
        autopct="%1.1f%%",
        colors=["#ff9999", "#66b3ff", "#99ff99"],
        startangle=90,
    )
    plt.title("Sex Distribution", fontsize=14)
    plt.savefig(
        os.path.join(save_dir, "sex_distribution.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    # Localization distribution
    plt.figure(figsize=(12, 6))
    loc_counts = df["localization"].value_counts()
    plt.barh(loc_counts.index, loc_counts.values, color="steelblue", edgecolor="black")
    plt.xlabel("Number of Images", fontsize=12)
    plt.ylabel("Body Location", fontsize=12)
    plt.title("Lesion Localization Distribution", fontsize=14)
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, "localization_distribution.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print(f"Saved metadata distribution plots to {save_dir}")


if __name__ == "__main__":
    # Test data loading
    df = load_metadata()
    train_df, val_df, test_df = create_stratified_split(df)

    # Generate visualizations
    plot_class_distribution(df, os.path.join(FIGURES_DIR, "class_distribution.png"))
    plot_sample_images(df, os.path.join(FIGURES_DIR, "sample_images.png"))
    plot_metadata_distributions(df, FIGURES_DIR)

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_df, val_df, test_df
    )

    print("DataLoader info:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
