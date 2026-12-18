# Symplectic Radicals, Subgroup Bell States, and Exact Capacities of Correlated Discrete Weyl Memory Channels

**Author:** Lluis Eriksson  
**License:** MIT (`LICENSE`)

This repository contains the complete manuscript, exact-Q zero-float verifier, 50-digit high-precision verification suite, adversarial `pytest` test suite, figure generator, and pure-`Init` Lean 4.36.0 formalization for the complete all-dimension resolution of the Karpov-Daems-Cerf conjecture (*Phys. Rev. A* **74**, 032320, 2006).

## Main Results

1. **Theorem 1 (Symplectic Radical & Explicit Wedderburn Decomposition):** Explicit unitary $V_k$ decomposing $W_{m,n}^{(k)} = U_{m,n} \otimes U_{m,kn}$ across all $d \ge 2$, $k \in \mathbb{Z}_d$ with radical order $g = \gcd(k+1, d)$ and sharp universal majorization ceiling $\operatorname{spec}(\mathcal{T}_k(ho)) \prec (g/d, \dots, g/d, 0, \dots, 0)$ attained by the $
u$-invariant rank-$g$ subgroup Bell state $|\Phi_gangle = g^{-1/2}\sum_{s=0}^{g-1}|sr, srangle$.
2. **Theorem 2 (All-Dimension Refutation of Karpov-Daems-Cerf):** Exact closed-form spectra and strict Schur majorization proving $|\Phi_2angle$ strictly outperforms both product states and maximally entangled states in every even dimension $d = 2m \ge 4$ for both QD and QCD channels (and $|\Phi_gangle$ in every composite dimension with $1 < g < d$, including odd $d=9, k=2, g=3$), plus persistent asymptotic capacity gain $(1-\eta)\log_2 g > 0$ bits at $\mu = 1$.
3. **Theorem 3 (Exact Full-Correlation QD Capacity):** Exact all-R'enyi Schur majorization and two-use Holevo capacity of $\mathcal{E}_2^{\mathrm{QD}, k}|_{\mu=1}$ for all $d \ge 2$, $
u \in [0,1]$, $\eta \in [0,1]$.
4. **Theorem 4 (Exact Full-Correlation QCD Optima & $
u = |\eta|$ Phase Boundary):** Exact global $S_\infty$ ($\eta, 
u \in [0,1]$), exact global $S_2$ across the entire physical domain $\eta \in [-1/(d-1), 1]$, $
u \in [0,1]$ with sharp boundary $
u = |\eta|$, and exact global all-R'enyi Schur majorization capacities at $
u \in \{0, 1\}$.
5. **Theorem 5 (Coprime / Odd-$d$ Phase-Correlated Regime):** Exact global min-entropy optimality of product states for all $\mu, \eta \in [0,1]$ at $
u = 0$ whenever $\gcd(k+1, d) = 1$, plus full Schur majorization at $\mu \in \{0, 1\}$.

## Verification Coverage & Reproduction

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error
python scripts/make_figures.py
(cd lean && lake build && lake env lean WeylMemory/AuditAxioms.lean)
python verify/check_tex_parity.py
sha256sum --check SHA256SUMS
```

- `verify/verify_zero_float.py`: AST `(0,0,0)` exact-Q verifier (`660` strict majorization certificates + `21` rational-interval von Neumann entropy counterexample gaps + Theorems 3-5 rational checks).
- `verify/hp_check.py`: 50-digit `mpmath` cross-check of Tables 1 and 2 and $O((\log d)/d)$ asymptotics (`HP_ALL_PASS`).
- `tests/test_adversarial.py`: `pytest -v -W error` (8 tests including brute-force Weyl channel match, Wedderburn unitary verification across 9 $(d,k)$ pairs, adversarial random-state checks, and negative controls).
- `lean/`: Pure `Init`-only Lean 4.36.0 (`warningAsError = true`, `26` theorems: `19` universal all-dimension algebraic/combinatorial theorems + `7` exact integer-scaled certificates; all axioms $\subseteq \{\mathrm{propext}, \mathrm{Quot.sound}\}$).
- `verify/check_tex_parity.py`: Real LaTeX table cell parser, dash/author lint, Lean axiom audit, and manifest parity (`TEX_PARITY_ALL_PASS`).
