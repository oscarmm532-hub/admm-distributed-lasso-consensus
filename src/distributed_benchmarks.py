import numpy as np


def generate_distributed_lasso_data(
    n_samples: int = 600,
    n_features: int = 80,
    n_nonzero: int = 12,
    n_workers: int = 5,
    noise_std: float = 0.35,
    heterogeneous: bool = False,
    seed: int = 42,
) -> dict:
  """Genera datos sintéticos dispersos y los particiona entre K nodos trabajadores."""
  rng = np.random.default_rng(seed)
  X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
  # Normalizar columnas para mejor condicionamiento
  X /= np.maximum(np.std(X, axis=0, keepdims=True), 1e-8)

  w_true = np.zeros(n_features, dtype=float)
  support_idx = rng.choice(n_features, size=min(n_nonzero, n_features), replace=False)
  w_true[support_idx] = rng.choice([-1.0, 1.0], size=len(support_idx)) * rng.uniform(0.8, 2.2, size=len(support_idx))

  y = X @ w_true + rng.normal(0.0, noise_std, size=n_samples)

  if heterogeneous:
    # Partición desbalanceada entre nodos
    raw_weights = rng.dirichlet(np.ones(n_workers) * 1.5)
    sizes = np.maximum(15, np.floor(raw_weights * n_samples).astype(int))
    diff = n_samples - int(np.sum(sizes))
    sizes[0] += diff
    splits = np.cumsum(sizes)[:-1]
    idx_perm = rng.permutation(n_samples)
    X_parts = np.split(X[idx_perm], splits)
    y_parts = np.split(y[idx_perm], splits)
  else:
    X_parts = np.array_split(X, n_workers)
    y_parts = np.array_split(y, n_workers)

  return {
      "X_full": X,
      "y_full": y,
      "X_parts": list(X_parts),
      "y_parts": list(y_parts),
      "w_true": w_true,
  }


def support_metrics(
    w_est: np.ndarray,
    w_true: np.ndarray,
    tol: float = 1e-2,
) -> dict:
  """Calcula L0 sparsity, precisión, recall, F1 de soporte y error relativo."""
  est_supp = np.abs(w_est) > tol
  true_supp = np.abs(w_true) > tol

  tp = int(np.sum(est_supp & true_supp))
  fp = int(np.sum(est_supp & ~true_supp))
  fn = int(np.sum(~est_supp & true_supp))

  precision = tp / max(tp + fp, 1)
  recall = tp / max(tp + fn, 1)
  f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
  rel_err = float(np.linalg.norm(w_est - w_true) / max(np.linalg.norm(w_true), 1e-12))

  return {
      "nnz": int(np.sum(est_supp)),
      "precision": float(precision),
      "recall": float(recall),
      "f1": float(f1),
      "rel_err": rel_err,
  }
