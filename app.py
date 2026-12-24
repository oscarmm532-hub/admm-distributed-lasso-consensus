import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from admm_lasso import solve_consensus_admm, solve_fista, solve_ista
from distributed_benchmarks import generate_distributed_lasso_data, support_metrics

st.set_page_config(
    page_title="ADMM Distributed LASSO Consensus Lab",
    page_icon="🌐",
    layout="wide",
)

st.title("🌐 Distributed LASSO via Consensus ADMM")
st.markdown(
    "From-scratch **Consensus ADMM** solver built with **Python**, **NumPy**, **Pandas**, **Matplotlib**,"
    " and **Streamlit** to solve $\\ell_1$-regularized regression across $K$ worker nodes, comparing"
    " convergence, primal/dual residuals, and sparse support recovery against **ISTA** and **FISTA**."
)

with st.sidebar:
  st.header("Distributed Optimization Controls")
  n_workers = st.slider("Worker Nodes (K)", 2, 12, 5, 1)
  n_samples = st.slider("Total Samples (N)", 250, 1000, 600, 50)
  n_features = st.slider("Features (d)", 40, 120, 80, 10)
  lam = st.slider("L1 Penalty (λ)", 4.0, 45.0, 16.0, 2.0)
  rho = st.slider("Augmented Penalty (ρ)", 0.5, 20.0, 4.0, 0.5)
  max_iter = st.slider("Max Iterations", 30, 140, 80, 10)
  noise_std = st.slider("Observation Noise (σ)", 0.1, 1.0, 0.35, 0.05)
  heterogeneous = st.checkbox("Unbalanced Worker Shards", value=False)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

data = generate_distributed_lasso_data(
    n_samples=n_samples,
    n_features=n_features,
    n_nonzero=12,
    n_workers=n_workers,
    noise_std=noise_std,
    heterogeneous=heterogeneous,
    seed=int(seed),
)

admm_res = solve_consensus_admm(
    data["X_parts"],
    data["y_parts"],
    data["X_full"],
    data["y_full"],
    lam=lam,
    rho=rho,
    max_iter=max_iter,
)
ista_res = solve_ista(data["X_full"], data["y_full"], lam=lam, max_iter=max_iter)
fista_res = solve_fista(data["X_full"], data["y_full"], lam=lam, max_iter=max_iter)

m_admm = support_metrics(admm_res["w"], data["w_true"])
m_ista = support_metrics(ista_res["w"], data["w_true"])
m_fista = support_metrics(fista_res["w"], data["w_true"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("ADMM Final Objective", f"{admm_res['obj_history'][-1]:.2f}", delta=f"{admm_res['iters']} iters")
m2.metric("ADMM Support F1", f"{m_admm['f1']:.3f}", delta=f"NNZ: {m_admm['nnz']} / 12 true")
m3.metric("FISTA Final Objective", f"{fista_res['obj_history'][-1]:.2f}", delta=f"{fista_res['runtime_ms']:.1f} ms")
m4.metric("ADMM Rel. Weight Error", f"{m_admm['rel_err']:.3f}", delta=f"ISTA: {m_ista['rel_err']:.3f}")

col_obj, col_res = st.columns([1.08, 1.0])

with col_obj:
  st.subheader("1. Objective Convergence (ADMM vs. ISTA / FISTA)")
  fig1, ax1 = plt.subplots(figsize=(6.3, 4.2), dpi=120)
  best_obj = min(
      float(np.min(admm_res["obj_history"])),
      float(np.min(ista_res["obj_history"])),
      float(np.min(fista_res["obj_history"])),
  ) - 1e-6

  ax1.semilogy(
      np.arange(1, len(admm_res["obj_history"]) + 1),
      np.maximum(admm_res["obj_history"] - best_obj, 1e-6),
      color="#2563eb",
      linewidth=2.3,
      label=f"Consensus ADMM (K={n_workers})",
  )
  ax1.semilogy(
      np.arange(1, len(fista_res["obj_history"]) + 1),
      np.maximum(fista_res["obj_history"] - best_obj, 1e-6),
      color="#10b981",
      linewidth=2.0,
      linestyle="--",
      label="FISTA (Centralized)",
  )
  ax1.semilogy(
      np.arange(1, len(ista_res["obj_history"]) + 1),
      np.maximum(ista_res["obj_history"] - best_obj, 1e-6),
      color="#f59e0b",
      linewidth=1.8,
      linestyle=":",
      label="ISTA (Centralized)",
  )
  ax1.set_xlabel("Iteration")
  ax1.set_ylabel("f(w) − f* (log scale)")
  ax1.set_title("Suboptimality Gap Convergence", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=8.0, loc="upper right")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig1)
  plt.close(fig1)

with col_res:
  st.subheader("2. ADMM Primal & Dual Residuals")
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.2), dpi=120)
  iters = np.arange(1, len(admm_res["r_norm"]) + 1)
  ax2.semilogy(iters, np.maximum(admm_res["r_norm"], 1e-8), color="#dc2626", linewidth=2.1, label="Primal Residual ||r||₂")
  ax2.semilogy(iters, np.maximum(admm_res["s_norm"], 1e-8), color="#7c3aed", linewidth=2.1, label="Dual Residual ||s||₂")
  ax2.semilogy(iters, admm_res["eps_pri"], color="#dc2626", linestyle="--", alpha=0.55, label="ε_primal")
  ax2.semilogy(iters, admm_res["eps_dual"], color="#7c3aed", linestyle="--", alpha=0.55, label="ε_dual")
  ax2.set_xlabel("ADMM Iteration")
  ax2.set_ylabel("Residual Norm (log scale)")
  ax2.set_title("Consensus Feasibility & Optimality", fontsize=10.1, fontweight="bold")
  ax2.legend(fontsize=7.6, loc="upper right", ncol=2)
  ax2.grid(True, linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Sparse Weight Vector Recovery (True vs. Consensus ADMM)")
fig3, ax3 = plt.subplots(figsize=(11.5, 3.2), dpi=120)
idx = np.arange(n_features)
ax3.stem(idx, data["w_true"], linefmt="#111827", markerfmt="ko", basefmt=" ", label="True Sparse w*")
ax3.plot(idx, admm_res["w"], marker="x", markersize=5, linestyle="None", color="#2563eb", label="Consensus ADMM z")
ax3.set_xlabel("Feature Index j")
ax3.set_ylabel("Weight Value")
ax3.set_title("Recovered Support Across High-Dimensional Features", fontsize=10.1, fontweight="bold")
ax3.legend(fontsize=8.2, loc="upper right")
ax3.grid(True, linestyle="--", alpha=0.35)
fig3.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.18)
st.pyplot(fig3)
plt.close(fig3)

summary_df = pd.DataFrame([
    {
        "Solver": f"Consensus ADMM (K={n_workers})",
        "Final Obj": round(float(admm_res["obj_history"][-1]), 3),
        "Iterations": admm_res["iters"],
        "Runtime (ms)": round(admm_res["runtime_ms"], 2),
        "Non-Zero (L₀)": m_admm["nnz"],
        "Support F1": round(m_admm["f1"], 3),
        "Rel. Error": round(m_admm["rel_err"], 3),
    },
    {
        "Solver": "FISTA (Centralized)",
        "Final Obj": round(float(fista_res["obj_history"][-1]), 3),
        "Iterations": fista_res["iters"],
        "Runtime (ms)": round(fista_res["runtime_ms"], 2),
        "Non-Zero (L₀)": m_fista["nnz"],
        "Support F1": round(m_fista["f1"], 3),
        "Rel. Error": round(m_fista["rel_err"], 3),
    },
    {
        "Solver": "ISTA (Centralized)",
        "Final Obj": round(float(ista_res["obj_history"][-1]), 3),
        "Iterations": ista_res["iters"],
        "Runtime (ms)": round(ista_res["runtime_ms"], 2),
        "Non-Zero (L₀)": m_ista["nnz"],
        "Support F1": round(m_ista["f1"], 3),
        "Rel. Error": round(m_ista["rel_err"], 3),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
