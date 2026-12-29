"""Task translation shared by trainers, scoring and inference."""

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from torch import nn

from .metrics import evaluate_metrics
from .runtime import array, mask_padding


class Target:
    """Learn target shape and labels on the training fold only."""

    def __init__(self, y, classifier: bool, sequence: bool, spatial: bool, threshold, loss):
        y = array(y)
        self.sequence = sequence
        self.spatial = spatial
        self.threshold = threshold
        self.kind = "regression"
        self.squeeze = False
        if classifier:
            if sequence or spatial:
                raise ValueError("Classifiers require pooled sequence features and sample labels")
            check_classification_targets(y)
            if y.ndim == 2 and y.shape[1] > 1:
                self.kind = "multilabel"
                self.classes = np.arange(y.shape[1])
                self.width = y.shape[1]
            else:
                self.kind = "classification"
                self.encoder = LabelEncoder().fit(y.reshape(-1))
                self.classes = self.encoder.classes_
                if len(self.classes) < 2:
                    raise ValueError("Classification requires at least two classes")
                self.width = (
                    1
                    if len(self.classes) == 2
                    and loss != "cross_entropy"
                    and not isinstance(loss, nn.CrossEntropyLoss)
                    else len(self.classes)
                )
            if np.ndim(threshold) and (
                self.kind != "multilabel" or np.shape(threshold) != (self.width,)
            ):
                raise ValueError("Use a scalar threshold or one threshold per multilabel output")
            if not np.all((np.asarray(threshold) >= 0) & (np.asarray(threshold) <= 1)):
                raise ValueError("Probability thresholds must be in [0,1]")
        else:
            axis = 1 + int(sequence)
            self.squeeze = not spatial and y.ndim == axis
            if not self.squeeze and y.ndim != axis + 1 + 2 * int(spatial):
                raise ValueError("Regression target rank does not match pooling or spatial output")
            self.width = 1 if self.squeeze else y.shape[axis]
            self.shape = y.shape[axis:]

    def encode(self, y, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """Return the tensor expected by a logit or continuous loss."""
        y = array(y)
        if len(x) != len(y):
            raise ValueError("Different sample counts for X and y")
        dtype = torch.float32
        if self.kind == "classification":
            if y.shape not in ((len(x),), (len(x), 1)):
                raise ValueError("Expected a single label per sample")
            y = self.encoder.transform(y.reshape(-1))
            if self.width > 1:
                dtype = torch.long
            else:
                y = y[:, None]
        elif self.kind == "multilabel":
            if y.shape != (len(x), self.width) or not np.isin(y, [0, 1]).all():
                raise ValueError("Expected a binary multilabel indicator matrix")
        else:
            if (
                y.shape[1 + int(self.sequence) :] != self.shape
                or (self.sequence and y.shape[1] != x.shape[1])
                or (self.spatial and y.shape[-2:] != tuple(x.shape[-2:]))
            ):
                raise ValueError("Incompatible regression target dimensions")
            if self.squeeze:
                y = y[..., None]
        result = torch.as_tensor(np.ascontiguousarray(y), device=x.device, dtype=dtype)
        if self.sequence and lengths is not None:
            result = mask_padding(result, lengths)
        if not result.isfinite().all():
            raise ValueError("Targets must be finite")
        return result

    def loss_function(self, name, weights, device):
        """Build a loss on raw network outputs."""
        if callable(name):
            if weights is not None:
                raise ValueError("Configure weights on the custom loss directly")
            return name.to(device) if isinstance(name, nn.Module) else name
        if self.kind == "regression":
            options = {
                "mse": nn.MSELoss,
                "mae": nn.L1Loss,
                "huber": nn.HuberLoss,
                "smooth_l1": nn.SmoothL1Loss,
            }
            if (name or "mse").lower() not in options:
                raise ValueError("Unsupported regression loss")
            return options[(name or "mse").lower()]()
        binary = self.width == 1 or self.kind == "multilabel"
        name = name or ("bce" if binary else "cross_entropy")
        if name not in (("bce", "focal") if binary else ("cross_entropy", "focal")):
            raise ValueError("Loss incompatible with label representation")
        w = None
        scale = 1.0
        if weights is not None:
            if isinstance(weights, dict):
                weights = [weights[k] for k in self.classes]
            w = torch.as_tensor(weights, dtype=torch.float32, device=device)
            if w.shape != (len(self.classes),) or not w.isfinite().all() or (w <= 0).any():
                raise ValueError("Supply one positive weight per class or label")
            if self.width == 1:
                scale = w[0]
                w = w[1:] / scale
        return ClassificationLoss(binary, w, scale, name == "focal")

    def probabilities(self, z):
        """Translate raw logits to probabilities."""
        if self.width == 1:
            p = expit(z)
            return np.column_stack((1 - p, p))
        return expit(z) if self.kind == "multilabel" else softmax(z, axis=-1)

    def decode(self, z, original=True):
        """Recover the original target shape and label domain."""
        if self.kind == "regression":
            return z.squeeze(-1) if self.squeeze else z
        p = self.probabilities(z)
        if self.kind == "multilabel":
            return (p >= self.threshold).astype(int)
        labels = (p[:, 1] >= self.threshold).astype(int) if p.shape[1] == 2 else p.argmax(1)
        return self.encoder.inverse_transform(labels) if original else labels

    def metrics(self, y, z, metrics):
        """Compute metrics on encoded classes or time-flattened regression outputs."""
        if self.kind == "regression":
            axis = 1 if self.spatial and y.ndim == 4 else 2 if self.spatial else -1
            y, z = (np.moveaxis(a, axis, -1).reshape(-1, self.width) for a in (y, z))
            return evaluate_metrics(y, z, metrics)
        if self.kind == "classification":
            y = y.reshape(-1).astype(int)
        scores = np.column_stack([np.zeros(len(z)), z]) if self.width == 1 else z
        return evaluate_metrics(
            y,
            self.decode(z, False),
            metrics,
            task=self.kind,
            probabilities=self.probabilities(z),
            scores=scores,
        )


class ClassificationLoss(nn.Module):
    """Logit loss with optional focal modulation, gamma two."""

    def __init__(self, binary, weight, scale, focal):
        super().__init__()
        self.binary = binary
        self.loss = (
            nn.BCEWithLogitsLoss(pos_weight=weight, reduction="none")
            if binary
            else nn.CrossEntropyLoss(weight=weight, reduction="none")
        )
        self.scale = scale
        self.focal = focal

    def forward(self, z, y):
        value = self.loss(z, y) * self.scale
        if self.focal:
            p = (
                torch.sigmoid(z * (2 * y - 1))
                if self.binary
                else z.softmax(1).gather(1, y[:, None]).flatten()
            )
            value = value * (1 - p).square()
        if not self.binary and self.loss.weight is not None:
            return value.sum() / self.loss.weight[y].sum()
        return value.mean()
