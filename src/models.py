import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision import models


class ResNet50Classifier(nn.Module):
    """
    ResNet-50 pre-trained model fine-tuned for skin lesion classification.
    Uses transfer learning with ImageNet weights.
    """

    def __init__(self, num_classes=7, pretrained=True, freeze_backbone=False):
        """
        Args:
            num_classes: Number of output classes (7 for HAM10000)
            pretrained: Whether to use ImageNet pretrained weights
            freeze_backbone: Whether to freeze the backbone layers
        """
        super(ResNet50Classifier, self).__init__()

        # Load pretrained ResNet-50
        if pretrained:
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V2
            )
        else:
            self.backbone = models.resnet50(weights=None)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Replace the final fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    def get_features(self, x):
        """Extract features before the final classification layer."""
        # Get all layers except the final fc
        modules = list(self.backbone.children())[:-1]
        feature_extractor = nn.Sequential(*modules)
        features = feature_extractor(x)
        return features.view(features.size(0), -1)


class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-B0 model for comparison (lighter alternative).
    """

    def __init__(self, num_classes=7, pretrained=True):
        super(EfficientNetClassifier, self).__init__()

        if pretrained:
            self.backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
            )
        else:
            self.backbone = models.efficientnet_b0(weights=None)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5), nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class LogisticRegressionBaseline:
    """
    Logistic Regression baseline using HOG features or flattened pixels.
    This serves as a simpler baseline to compare against deep learning.
    """

    def __init__(self, max_iter=1000, C=1.0):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=max_iter,
            C=C,
            multi_class="multinomial",
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        )
        self.is_fitted = False

    def extract_features(self, images):
        """
        Extract simple features from images.
        Uses color histograms and basic statistics.
        """
        features = []
        for img in images:
            if isinstance(img, torch.Tensor):
                img = img.numpy()

            # Reshape if needed (C, H, W) -> (H, W, C)
            if img.shape[0] == 3:
                img = np.transpose(img, (1, 2, 0))

            hist_features = []
            for channel in range(3):
                hist, _ = np.histogram(img[:, :, channel], bins=32, range=(0, 1))
                hist_features.extend(hist / hist.sum())

            # Basic statistics per channel
            for channel in range(3):
                channel_data = img[:, :, channel]
                hist_features.extend(
                    [
                        channel_data.mean(),
                        channel_data.std(),
                        channel_data.min(),
                        channel_data.max(),
                    ]
                )

            features.append(hist_features)

        return np.array(features)

    def fit(self, X, y):
        """Fit the logistic regression model."""
        features = self.extract_features(X)
        features_scaled = self.scaler.fit_transform(features)
        self.model.fit(features_scaled, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        """Predict class labels."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        features = self.extract_features(X)
        features_scaled = self.scaler.transform(features)
        return self.model.predict(features_scaled)

    def predict_proba(self, X):
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        features = self.extract_features(X)
        features_scaled = self.scaler.transform(features)
        return self.model.predict_proba(features_scaled)


def get_model(model_name="resnet50", num_classes=7, pretrained=True):
    """
    Factory function to get model by name.

    Args:
        model_name: One of 'resnet50', 'efficientnet', 'logistic'
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights

    Returns:
        Model instance
    """
    if model_name == "resnet50":
        return ResNet50Classifier(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "efficientnet":
        return EfficientNetClassifier(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "logistic":
        return LogisticRegressionBaseline()
    else:
        raise ValueError(f"Unknown model: {model_name}")


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing model creation...")

    resnet = get_model("resnet50")
    print(f"ResNet-50 parameters: {count_parameters(resnet):,}")

    effnet = get_model("efficientnet")
    print(f"EfficientNet-B0 parameters: {count_parameters(effnet):,}")

    dummy_input = torch.randn(2, 3, 224, 224)
    output = resnet(dummy_input)
    print(f"ResNet-50 output shape: {output.shape}")

    output = effnet(dummy_input)
    print(f"EfficientNet-B0 output shape: {output.shape}")
