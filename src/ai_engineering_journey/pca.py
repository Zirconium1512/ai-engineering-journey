"""Principal Component Analysis from scratch."""

import numpy as np


def pca(data: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce data to n_components dimensions, keeping as much variance as possible.

    Args:
        data: shape (n_samples, n_features), one point per row
        n_components: how many dimensions to keep (1 to n_features)

    Returns:
        projected: shape (n_samples, n_components), the data in the new, smaller space
        components: shape (n_features, n_components), the top directions as columns
        explained_ratio: shape (n_features,), the fraction of variance each direction captures, biggest first

    Raises:
        ValueError: if data is not 2D, or n_components is out of range.
    """
    if data.ndim != 2:
        raise ValueError("data must be 2D: (n_samples, n_features)")
    n_samples, n_features = data.shape
    if not 1 <= n_components <= n_features:
        raise ValueError(f"n_components must be between 1 and {n_features}")

    centred = data - data.mean(axis=0)                   # Step 1: centre
    covariance = centred.T @ centred / n_samples         # Step 2: covariance (n_features × n_features)
    values, vectors = np.linalg.eigh(covariance)         # Step 3: eigenvectors (smallest first)

    order = np.argsort(values)[::-1]                     # Step 4: biggest first
    values = values[order]
    vectors = vectors[:, order]                          # reorder the COLUMNS to match
    components = vectors[:, :n_components]               # keep the top k columns

    projected = centred @ components                     # Step 5: project → (n_samples, n_components)
    explained_ratio = values / values.sum()
    return projected, components, explained_ratio