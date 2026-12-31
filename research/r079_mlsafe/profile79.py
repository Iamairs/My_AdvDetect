"""Clean-only detector shared between the manual and CNN descriptors."""
import torch

from common79 import P
from research.mechanisms.common import fit_profile, distance_profile


def fit_clean(x, predictions, labels):
    x = x.flatten(1).float().cpu()
    labels = torch.as_tensor(labels).long()
    pred = torch.as_tensor(predictions).long()
    good = pred == labels
    location = x[good].mean(0)
    scale = x[good].std(0, correction=0).clamp_min(1e-10)
    profile = fit_profile((x - location) / scale, pred, labels, int(labels.max()) + 1,
                          ridge=P["normal"]["covariance_ridge"])
    profile.update(location=location, scale=scale)
    return profile


def anomaly(x, prediction, profile):
    z = (x.flatten(1).float().cpu() - profile["location"]) / profile["scale"]
    labels = torch.as_tensor(prediction).long()
    return distance_profile(z, labels, profile).numpy()
