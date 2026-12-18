# Symplectic Radicals, Subgroup Bell States, and Exact Capacities of Correlated Discrete Weyl Memory Channels

**Refutation of the Karpov-Daems-Cerf (2006) Conjecture**

Author: Lluis Eriksson
License: MIT
Release: `v1.1`

## Summary

This repository contains the complete manuscript (`paper/main.tex`, `paper/main.pdf`) and five-layer verification suite accompanying the unconditional all-dimension refutation of the Karpov-Daems-Cerf conjecture (*Phys. Rev. A* **74**, 032320, 2006) for two-use $d$-dimensional quantum depolarizing (QD) and quasi-classical depolarizing (QCD) discrete Weyl memory channels:

- **Theorem 1 (Explicit Wedderburn Decomposition):** Explicit unitary $V_k$ governed by the symplectic radical order $g = \gcd(k+1, d)$, sharp universal majorization ceiling $\mathrm{spec}(\mathcal{T}_k(\rho)) \prec ((g/d)^{\times r}, 0^{\times(d^2-r)})$, and exact $\nu$-invariance of the rank-$g$ subgroup Bell state $|\Phi_g\rangle = g^{-1/2}\sum_{s=0}^{g-1}|sr, sr\rangle$.
- **Theorem 2 (All-Dimension Refutation):** Strict Schur majorization of *all* maximally entangled states at $\nu = 0, \mu \in [0, 1)$ in both QD and QCD channels across every even $d \ge 4$ ($k=1, g=2$) and every composite $d \ge 4$ admitting $1 < g < d$ (including odd composite $d=9, k=2, g=3$); universal separable lower bounds (exact global separable minimum at $|0,0\rangle$ for QD with $\gcd(k,d)=1$, global concavity bound for QCD, and full separable majorization at $\mu=1$); reflection-state $|\Psi_k\rangle$ boundary analysis; and persistent asymptotic gain $(1-\eta)\log_2 g > 0$ bits at $\mu = 1$.
- **Theorem 3:** Exact global two-use Holevo capacity and all-Rényi majorization optimum for full-correlation ($\mu=1$) QD channels across all $d \ge 2, \nu \in [0,1], \eta \in [0,1]$ (with generalized-Bell equality characterization over all pure and mixed states).
- **Theorem 4 & Corollary 1:** Full-space commuting three-projection Hilbert-Schmidt factorization of $\mu=1$ QCD channels, exact global Rényi-$2$ entropy $S_2$ on $\eta \in [-1/(d-1), 1]$, exact global min-entropy $S_\infty$ on $\eta \in [0,1]$ (and complete negative-$\eta$ classification for $r=2$ vs $r \ge 3$), sharp phase boundary $\nu = |\eta|$ for $r \ge 2$, strict $S_2$ separation over all maximally entangled states for $0 < \nu < \eta < 1$, and exact global all-Rényi capacities at $\nu \in \{0,1\}$.
- **Theorem 5:** Global min-entropy optimality of product states $|0,0\rangle$ in the coprime regime $\gcd(k+1, d) = 1$ (all odd $d \ge 3$ at $k=1$) for all $\mu, \eta \in [0,1]$, plus full Schur majorization at $\mu \in \{0,1\}$.

## Five-Layer Verification Suite

1. **Zero-float exact-$\mathbb{Q}$ interval verifier (`verify/verify_zero_float.py`):** Self-audited AST `(0, 0, 0)`, certifies 484 exact-$\mathbb{Q}$ strict majorization checks and all 16 Table 1 ALL-SEP / ALL-ME rational-interval von Neumann entropy counterexamples (interval width $< 10^{-23}$).
2. **50-digit `mpmath` verifier (`verify/hp_check.py`):** Cross-checks all 16 Table 1 rows, all 7 Table 2 crossover rows, and $O((\log d)/d)$ asymptotics (`HP_ALL_PASS`).
3. **Adversarial pytest suite (`tests/test_adversarial.py`):** 11 tests (`pytest -v -W error`) covering brute-force $d^4$ Weyl sums, unitary $V_k$, full-space 3-projection identity + inter-sector coherence check, reflection state $|\Psi_k\rangle$, global ALL-SEP and ALL-ME random-state checks, negative-$\eta$ boundaries ($r=1,2,3$), Remark 1, and 16/16 JSON cert parity.
4. **Pure-`Init` Lean 4.36.0 formalization (`lean/WeylMemory/`):** 30 theorems (`-DwarningAsError=true`, 0 `sorry`/`admit`/`native_decide`, all 30 axioms strictly $\subseteq \{\mathrm{propext}, \mathrm{Quot.sound}\}$).
5. **TeX parity & integrity (`verify/check_tex_parity.py`, `SHA256SUMS`):** Parses real LaTeX cells of Tables 1 and 2 against JSON certs, audits Lean axioms, and verifies `sha256sum -c SHA256SUMS` in GitHub Actions CI.

## Quick Reproduction

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error
python scripts/make_figures.py
(cd lean && lake build && lake env lean WeylMemory/AuditAxioms.lean)
python verify/check_tex_parity.py
sha256sum -c SHA256SUMS
```
