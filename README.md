# DORM L-BFGS: A Diagonally-Scaled Optimal Recursive Momentum Stochastic Quasi-Newton Method Without Full-Batch Gradient Snapshots or Sample Overlap (In Preparation)

<img width="1000" height="1000" alt="dorm_algpseudocode" src="https://github.com/user-attachments/assets/a95fab4c-f4e1-4a55-9b0d-f765d6c73808" />

## Working Abstract

*Stochastic quasi-Newton (SQN) variants of the Limited-Memory BFGS (L-BFGS) algorithm are effective for large-scale optimization, yet SQN methods are naturally plagued by unstable inverse Hessian approximations due to mini-batch gradient noise. While variance-reduction techniques (e.g., SVRG) stabilize these updates, they incur prohibitive computational costs by requiring periodic $O(n)$ full-batch gradient snapshots, thereby limiting the scalability of such methods in parallel-distributed high-performance computing (HPC) workflows. Conversely, multi-batch L-BFGS, as introduced by Berahas et al., mitigates noise by requiring sample-overlapping intersections between consecutive mini-batches, introducing data synchronization overhead. We propose DORM (Diagonally-Scaled Optimal Recursive Momentum) L-BFGS, a fully streaming, snapshot-free stochastic quasi-Newton optimizer. DORM L-BFGS integrates recursive momentum gradient tracking with limited-memory curvature updates that operate over independent mini-batches without requiring sample overlap. DORM L-BFGS dynamically embeds an RMS-propagated diagonal preconditioner directly into the two-loop recursion as the base inverse Hessian approximation $H_0^{(k)}$ and a sample-aligned double-evaluation scheme that decouples tracking error from secant curvature estimates, while a two-sided geometric envelope safeguarding mechanism with Powell-type damping strictly maintains positive definiteness and bounded Hessian spectra. We show optimal iteration complexities of $O(...)$ for strongly convex objectives and $O(...)$ for non-convex objectives to reach $\epsilon$-accuracy for DORM L-BFGS. We evaluate DORM L-BFGS across non-convex machine learning (ML) benchmarks, high-dimensional 4D-Var geophysical data assimilation tasks, and physics-informed neural networks (PINNs) for both the 1D Kuramoto-Sivashinsky (KS) and 2D Gross-Pitaevskii (GP) equations. Across these domains, we compare DORM L-BFGS against direct SQN variants (Stochastic L-BFGS, Multi-Batch L-BFGS, SdLBFGS, oLBFGS), variance-reduced first-order methods (STORM, STORM+), adaptive first-order methods and modern ML preconditioners (Adam, AdamW, SOAP, Muon), and scientific PDE/optimization solvers, including preconditioned Riemannian L-BFGS, preconditioned conjugate gradient (PCG), and Jacobian-free Newton-Krylov (JFNK), as well as numerical time-stepping reference schemes (ETDRK4).*

## Citation

This manuscript is currently in preparation. In the meantime, you may cite the software and draft as:

```bibtex
@unpublished{Li2026_DORM,
  author = {Li, Don},
  title  = {DORM L-BFGS: A Diagonally-Scaled Optimal Recursive Momentum Multi-Batch Quasi-Newton Method Without Full-Batch Gradient Snapshots or Sample Overlap},
  note   = {Manuscript in preparation. Code available at \url{[https://github.com/donlipdx-engr/DORM-L-BFGS](https://github.com/donlipdx-engr/DORM-L-BFGS)}},
  year   = {2026}
}
