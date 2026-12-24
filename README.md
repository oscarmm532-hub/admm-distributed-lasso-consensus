# Distributed LASSO via Consensus ADMM

A from-scratch **Consensus ADMM** solver built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** to solve $\ell_1$-regularized regression across $K$ independent worker shards, benchmarking objective convergence, primal/dual feasibility residuals, and sparse support recovery against centralized **ISTA** and **FISTA**.

🚀 **Live Demo:** [Try the Consensus ADMM LASSO Lab Here](https://oscar-admm-distributed-laso.streamlit.app/)

## Modular Distributed Optimization Architecture
```mermaid
flowchart LR
    A["High-Dim Sparse Data<br/>Partitioned into K Shards"] --> B["Local Worker Updates (xᵢ)<br/>Cached (AᵢᵀAᵢ + ρI)⁻¹"]
    B --> C["Global Consensus Variable (z)<br/>Soft-Thresholding Aggregation"]
    C --> D["Dual Variable Update (uᵢ)<br/>Primal & Dual Residual Check"]
    D --> E["Benchmarking vs. ISTA / FISTA<br/>Suboptimality Gap • Support F1"]
```

## Project Structure
* `src/admm_lasso.py` — Implements the soft-thresholding proximal operator, **Consensus ADMM** with per-worker Gram matrix caching, and centralized **ISTA** / **FISTA** baselines.
* `src/distributed_benchmarks.py` — Generates high-dimensional sparse regression instances with balanced or unbalanced (heterogeneous) worker shards and computes support recovery metrics (**L₀ sparsity**, precision, recall, F1, and relative weight error).
* `app.py` — Interactive Streamlit workstation with controls for worker count ($K$), sample size ($N$), features ($d$), $\ell_1$ penalty ($\lambda$), augmented Lagrangian parameter ($\rho$), noise, and shard imbalance, visualizing suboptimality convergence, primal/dual residual curves, and sparse weight recovery.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Cached Local Factorizations:** Precomputes $(A_i^T A_i + \rho I)^{-1}$ once per worker node so each ADMM iteration reduces to fast matrix-vector products.
* **Primal & Dual Stopping Criteria:** Tracks $\|r\|_2$ and $\|s\|_2$ against Boyd et al.'s adaptive tolerances ($\varepsilon_{\text{pri}}, \varepsilon_{\text{dual}}$) at every iteration.
* **Heterogeneous Shard Robustness:** Allows toggling unbalanced Dirichlet data partitions across workers to inspect consensus stability under realistic non-uniform workloads.
<img width="930" height="363" alt="image" src="https://github.com/user-attachments/assets/a1cdafbd-8ceb-4c94-b01d-0db7fa1ded67" />

