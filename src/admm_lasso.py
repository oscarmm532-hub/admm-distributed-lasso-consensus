import time
import numpy as np


def soft_threshold(x: np.ndarray, kappa: float) -> np.ndarray:
  """Operador proximal para la norma L1 (umbralización suave)."""
  return np.sign(x) * np.maximum(np.abs(x) - kappa, 0.0)


def lasso_objective(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
) -> float:
  """Función objetivo LASSO: 0.5 * ||Xw - y||_2^2 + lam * ||w||_1."""
  res = X @ w - y
  return float(0.5 * np.dot(res, res) + lam * np.sum(np.abs(w)))


def solve_consensus_admm(
    X_parts: list[np.ndarray],
    y_parts: list[np.ndarray],
    X_full: np.ndarray,
    y_full: np.ndarray,
    lam: float = 12.0,
    rho: float = 4.0,
    max_iter: int = 80,
    tol_abs: float = 1e-4,
    tol_rel: float = 1e-3,
) -> dict:
  """ADMM en modo Consenso para LASSO distribuido sobre K nodos trabajadores."""
  t0 = time.perf_counter()
  k = len(X_parts)
  d = X_full.shape[1]

  # Variables locales x_i, variable global z y duales escalados u_i
  x_local = np.zeros((k, d), dtype=float)
  z = np.zeros(d, dtype=float)
  u = np.zeros((k, d), dtype=float)

  # Precomputo (caché) por nodo: A_i^T A_i + rho * I y A_i^T y_i
  eye = np.eye(d, dtype=float)
  gram_inv = []
  xty_list = []
  for Xi, yi in zip(X_parts, y_parts):
    gram_inv.append(np.linalg.inv(Xi.T @ Xi + rho * eye))
    xty_list.append(Xi.T @ yi)

  obj_hist = []
  r_norm_hist = []
  s_norm_hist = []
  eps_pri_hist = []
  eps_dual_hist = []

  for _ in range(max_iter):
    # 1. Actualización paralela local x_i
    for i in range(k):
      rhs = xty_list[i] + rho * (z - u[i])
      x_local[i] = gram_inv[i] @ rhs

    # 2. Actualización global z (soft-thresholding del promedio)
    z_old = z.copy()
    x_bar = np.mean(x_local, axis=0)
    u_bar = np.mean(u, axis=0)
    z = soft_threshold(x_bar + u_bar, lam / (k * rho))

    # 3. Actualización dual u_i
    u += x_local - z[None, :]

    # Diagnósticos de convergencia (residuos primal y dual)
    r_mat = x_local - z[None, :]
    r_norm = float(np.sqrt(np.sum(r_mat**2)))
    s_norm = float(np.sqrt(k) * rho * np.linalg.norm(z - z_old))

    eps_pri = float(
        np.sqrt(k * d) * tol_abs
        + tol_rel * max(np.linalg.norm(x_local), np.sqrt(k) * np.linalg.norm(z))
    )
    eps_dual = float(
        np.sqrt(k * d) * tol_abs + tol_rel * rho * np.linalg.norm(u)
    )

    obj_hist.append(lasso_objective(X_full, y_full, z, lam))
    r_norm_hist.append(r_norm)
    s_norm_hist.append(s_norm)
    eps_pri_hist.append(eps_pri)
    eps_dual_hist.append(eps_dual)

    if r_norm <= eps_pri and s_norm <= eps_dual:
      break

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "w": z,
      "obj_history": np.array(obj_hist, dtype=float),
      "r_norm": np.array(r_norm_hist, dtype=float),
      "s_norm": np.array(s_norm_hist, dtype=float),
      "eps_pri": np.array(eps_pri_hist, dtype=float),
      "eps_dual": np.array(eps_dual_hist, dtype=float),
      "iters": len(obj_hist),
      "runtime_ms": float(elapsed_ms),
  }


def solve_ista(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 12.0,
    max_iter: int = 80,
) -> dict:
  """Baseline centralizado ISTA (Proximal Gradient)."""
  t0 = time.perf_counter()
  d = X.shape[1]
  L = float(np.linalg.norm(X, ord=2) ** 2)
  step = 1.0 / max(L, 1e-8)

  w = np.zeros(d, dtype=float)
  obj_hist = []
  for _ in range(max_iter):
    grad = X.T @ (X @ w - y)
    w = soft_threshold(w - step * grad, lam * step)
    obj_hist.append(lasso_objective(X, y, w, lam))

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "w": w,
      "obj_history": np.array(obj_hist, dtype=float),
      "iters": len(obj_hist),
      "runtime_ms": float(elapsed_ms),
  }


def solve_fista(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 12.0,
    max_iter: int = 80,
) -> dict:
  """Baseline centralizado FISTA (Accelerated Proximal Gradient)."""
  t0 = time.perf_counter()
  d = X.shape[1]
  L = float(np.linalg.norm(X, ord=2) ** 2)
  step = 1.0 / max(L, 1e-8)

  w = np.zeros(d, dtype=float)
  v = np.zeros(d, dtype=float)
  t = 1.0
  obj_hist = []
  for _ in range(max_iter):
    w_prev = w.copy()
    grad = X.T @ (X @ v - y)
    w = soft_threshold(v - step * grad, lam * step)
    t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
    v = w + ((t - 1.0) / t_next) * (w - w_prev)
    t = t_next
    obj_hist.append(lasso_objective(X, y, w, lam))

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "w": w,
      "obj_history": np.array(obj_hist, dtype=float),
      "iters": len(obj_hist),
      "runtime_ms": float(elapsed_ms),
  }
