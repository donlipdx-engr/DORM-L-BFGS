# DORM L-BFGS: A Diagonally-Scaled Optimal Recursive Momentum Stochastic Quasi-Newton Method Without Full-Batch Gradient Snapshots or Sample Overlap (In Preparation)

<img width="1804" height="682" alt="gpe3d_wallclock_relerror" src="https://github.com/user-attachments/assets/3a7024d2-8c5d-4a46-9b39-6800ac6546e3" />


<img width="1000" height="1000" alt="dorm_algpseudocode" src="https://github.com/user-attachments/assets/a95fab4c-f4e1-4a55-9b0d-f765d6c73808" />

## Working Abstract

*Stochastic quasi-Newton (SQN) variants of the Limited-Memory BFGS (L-BFGS) algorithm are effective for large-scale optimization, yet SQN methods are naturally plagued by unstable inverse Hessian approximations due to (mini-batch) gradient noise. While variance-reduction techniques (e.g., SVRG) stabilize these updates, they incur prohibitive computational costs by requiring periodic $O(n)$ full-batch gradient snapshots. Conversely, multi-batch L-BFGS, as introduced by Berahas et al., mitigates noise by requiring sample-overlapping intersections between consecutive mini-batches, introducing data synchronization overhead. We propose DORM (Diagonally-Scaled Optimal Recursive Momentum) L-BFGS, a fully streaming, snapshot-free SQN method that integrates recursive momentum gradient tracking with limited-memory curvature updates that operate over independent mini-batches without requiring sample overlap. We show optimal iteration complexities of $O(\kappa \text{ln}(\frac{1}{\epsilon}))$ for strongly convex objectives and $O(\epsilon^{-3})$ for non-convex objectives to reach $\epsilon$-accuracy for DORM L-BFGS. We evaluate DORM L-BFGS across physics-informed neural networks (PINNs) for the 1D Kuramoto-Sivashinsky, 2D Allen-Cahn, and 3D Gross-Pitaevskii equations, as well as for 4D-Var geophysical data assimilation tasks. The results of our numerical experiments suggest that DORM L-BFGS has promise as a variance-reduced SQN method for memory-constrained scientific machine learning (SciML) on high-dimensional stiff PDE systems.*

## Citation

This manuscript is currently in preparation. In the meantime, you may cite the software and draft as:

```bibtex
@unpublished{Li2026_DORM,
  author = {Li, Don},
  title  = {DORM L-BFGS: A Diagonally-Scaled Optimal Recursive Momentum Stochastic Quasi-Newton Method Without Full-Batch Gradient Snapshots or Sample Overlap},
  note   = {Manuscript in preparation. Code available at \url{[https://github.com/donlipdx-engr/DORM-L-BFGS](https://github.com/donlipdx-engr/DORM-L-BFGS)}},
  year   = {2026}
}
