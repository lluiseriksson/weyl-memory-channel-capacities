"""Adversarial pytest suite for correlated discrete Weyl memory channel resolution.

Run with: pytest -v -W error
Covers:
  1. Exact match between brute-force d^4 Weyl operator sum and closed-form
     operator identities (Proposition 1) for QD, QCD, and general k-correlated channels.
  2. Unitarity and exact Wedderburn block-diagonalization V_k T_k(rho) V_k^+
     = direct_sum (I_r / r) (x) sigma_{alpha,beta} across 9 (d, k) pairs.
  3. Exact nu-invariance of E_2(|Phi_g><Phi_g|) across QD and QCD.
  4. Adversarial unconstrained numerical checks of Theorem 3, Theorem 4 (including
     full-space 3-projection identity and inter-sector coherence check), and Theorem 5.
  5. Global ALL-SEPARABLE and ALL-MAXIMALLY-ENTANGLED bounds, including the
     maximally entangled reflection state |Psi_k> tie at mu=1, nu=0 and strict loss
     for mu < 1 or 0 < nu < eta < 1.
  6. Negative controls: strict violation of KDC maximality over ALL separable and
     ALL maximally entangled states, negative-eta boundaries across r=1, 2, >=3,
     odd-d QD non-majorization by |0,0> at intermediate mu, and 16/16 cert parity.
"""

import json
import math
import os
import numpy as np
from scipy.linalg import eigvalsh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vn_ent_bits(rho):
    e = np.real(eigvalsh(rho))
    e = e[e > 1e-15]
    return float(-np.sum(e * np.log2(e)))


def build_weyl(d):
    omega = np.exp(2j * np.pi / d)
    U = {}
    for m in range(d):
        for n in range(d):
            M = np.zeros((d, d), dtype=complex)
            for j in range(d):
                M[(j + m) % d, j] = omega ** (j * n)
            U[(m, n)] = M
    return U


def apply_brute(rho, d, mu, nu, eta, k=1, kind="QD"):
    U = build_weyl(d)
    if kind == "QD":
        q = (1.0 - eta) / (d * d)
        p = eta + q
        qmn = {(m, n): (p if (m == 0 and n == 0) else q) for m in range(d) for n in range(d)}
    else:
        q = (1.0 - eta) / (d * d)
        p = (eta / d) + q
        qmn = {(m, n): (p if m == 0 else q) for m in range(d) for n in range(d)}
    tmp = np.zeros_like(rho, dtype=complex)
    for (m, n), w in qmn.items():
        K = np.kron(U[(m, n)], np.eye(d))
        tmp += w * (K @ rho @ K.conj().T)
    e1e1 = np.zeros_like(rho, dtype=complex)
    for (m, n), w in qmn.items():
        K = np.kron(np.eye(d), U[(m, n)])
        e1e1 += w * (K @ tmp @ K.conj().T)
    corr = np.zeros_like(rho, dtype=complex)
    for (m, n), w in qmn.items():
        if 1.0 - nu > 0.0:
            K = np.kron(U[(m, n)], U[(m, (k * n) % d)])
            corr += w * (1.0 - nu) * (K @ rho @ K.conj().T)
        if nu > 0.0:
            K = np.kron(U[(m, n)], U[(m, (-n) % d)])
            corr += w * nu * (K @ rho @ K.conj().T)
    return (1.0 - mu) * e1e1 + mu * corr


def apply_closed_form(rho, d, mu, nu, eta, k=1, kind="QD"):
    rho4 = np.asarray(rho, dtype=complex).reshape(d, d, d, d)
    I = np.eye(d, dtype=complex)
    if kind == "QD":
        rhoA = np.einsum("ikjk->ij", rho4)
        rhoB = np.einsum("kikj->ij", rho4)
        e1e1 = (
            (eta ** 2) * rho4
            + (eta * (1.0 - eta) / d) * (np.einsum("ik,jl->ijkl", rhoA, I) + np.einsum("ik,jl->ijkl", I, rhoB))
            + ((1.0 - eta) / d) ** 2 * np.einsum("ik,jl->ijkl", I, I)
        )
    else:
        diag_rho = np.zeros_like(rho4)
        for i in range(d):
            for j in range(d):
                diag_rho[i, j, i, j] = rho4[i, j, i, j]
        diagA = np.diag(np.einsum("ikik->i", rho4))
        diagB = np.diag(np.einsum("kiki->i", rho4))
        e1e1 = (
            (eta ** 2) * diag_rho
            + (eta * (1.0 - eta) / d) * (np.einsum("ik,jl->ijkl", diagA, I) + np.einsum("ik,jl->ijkl", I, diagB))
            + ((1.0 - eta) / d) ** 2 * np.einsum("ik,jl->ijkl", I, I)
        )
    S_rho = np.zeros_like(rho4)
    for m in range(d):
        S_rho += np.roll(np.roll(np.roll(np.roll(rho4, m, axis=0), m, axis=1), m, axis=2), m, axis=3)
    S_rho /= d
    idx = np.arange(d)
    a = idx[:, None, None, None]
    b = idx[None, :, None, None]
    c = idx[None, None, :, None]
    e = idx[None, None, None, :]
    mask_k = ((a - c) + k * (b - e)) % d == 0
    mask_minus = ((a - c) - (b - e)) % d == 0
    T_k = S_rho * mask_k
    T_minus = S_rho * mask_minus
    if kind == "QD":
        corr = eta * rho4 + (1.0 - eta) * ((1.0 - nu) * T_k + nu * T_minus)
    else:
        Z_k = rho4 * mask_k
        Z_minus = rho4 * mask_minus
        corr = eta * ((1.0 - nu) * Z_k + nu * Z_minus) + (1.0 - eta) * ((1.0 - nu) * T_k + nu * T_minus)
    return ((1.0 - mu) * e1e1 + mu * corr).reshape(d * d, d * d)


def apply_proj_A(X, d):
    X4 = X.reshape(d, d, d, d)
    out = np.zeros_like(X4, dtype=complex)
    for m in range(d):
        out += np.roll(np.roll(np.roll(np.roll(X4, m, axis=0), m, axis=1), m, axis=2), m, axis=3)
    return (out / d).reshape(d * d, d * d)


def apply_proj_Z(X, d, s):
    X4 = X.reshape(d, d, d, d)
    idx = np.arange(d)
    a = idx[:, None, None, None]
    b = idx[None, :, None, None]
    c = idx[None, None, :, None]
    e = idx[None, None, None, :]
    mask = ((a - c) + s * (b - e)) % d == 0
    return (X4 * mask).reshape(d * d, d * d)


def build_Vk(d, k):
    g = math.gcd(k + 1, d)
    r = d // g
    u = ((k + 1) // g) % r
    u_inv = pow(u, -1, r) if r > 1 else 0
    omega = np.exp(2j * np.pi / d)
    V = np.zeros((d * d, d * d), dtype=complex)
    row = 0
    for alpha in range(g):
        for beta in range(g):
            for q in range(r):
                for t in range(r):
                    Delta = (beta + t * g) % d
                    q_shift = (q - k * t * u_inv) % r
                    vec = np.zeros(d * d, dtype=complex)
                    for s in range(g):
                        a = (q_shift + s * r) % d
                        b = (a + Delta) % d
                        vec[a * d + b] = (omega ** (-alpha * a)) / math.sqrt(g)
                    V[row, :] = vec.conj()
                    row += 1
    return V, g, r


def state_phig(d, g):
    r = d // g
    v = np.zeros(d * d, dtype=complex)
    for s in range(g):
        v[(s * r) * d + (s * r)] = 1.0 / math.sqrt(g)
    return np.outer(v, v.conj())


def state_reflection(d, k):
    v = np.zeros(d * d, dtype=complex)
    for b in range(d):
        a = (-k * b) % d
        v[a * d + b] = 1.0 / math.sqrt(d)
    return np.outer(v, v.conj())


def random_unitary(rng, d):
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    diag = np.diag(R)
    phases = diag / np.abs(diag)
    return Q * phases


def test_closed_form_matches_brute_force():
    rng = np.random.default_rng(101)
    for kind in ["QD", "QCD"]:
        for d, k in [(2, 1), (3, 1), (4, 1), (4, 2), (6, 2)]:
            A = rng.normal(size=(d * d, 3)) + 1j * rng.normal(size=(d * d, 3))
            rho = A @ A.conj().T
            rho /= np.trace(rho)
            out1 = apply_brute(rho, d, 0.73, 0.37, 0.61, k=k, kind=kind)
            out2 = apply_closed_form(rho, d, 0.73, 0.37, 0.61, k=k, kind=kind)
            assert np.max(np.abs(out1 - out2)) < 1e-14


def test_wedderburn_decomposition_and_origin_vector():
    rng = np.random.default_rng(202)
    for d, k in [(3, 1), (4, 1), (5, 1), (6, 1), (6, 2), (8, 1), (8, 3), (9, 2), (12, 3)]:
        V, g, r = build_Vk(d, k)
        assert np.max(np.abs(V @ V.conj().T - np.eye(d * d))) < 1e-13
        phi_g = np.zeros(d * d, dtype=complex)
        for s in range(g):
            phi_g[(s * r) * d + (s * r)] = 1.0 / math.sqrt(g)
        assert np.max(np.abs(V[0, :].conj() - phi_g)) < 1e-14
        A = rng.normal(size=(d * d, 2)) + 1j * rng.normal(size=(d * d, 2))
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        Tk_rho = apply_closed_form(rho, d, 1.0, 0.0, 0.0, k=k, kind="QD")
        rot = V @ Tk_rho @ V.conj().T
        rho_rot = V @ rho @ V.conj().T
        recon = np.zeros_like(rot)
        blk = r * r
        for bidx in range(g * g):
            sub_rho = rho_rot[bidx * blk:(bidx + 1) * blk, bidx * blk:(bidx + 1) * blk].reshape(r, r, r, r)
            sigma = np.einsum("qiqj->ij", sub_rho)
            recon[bidx * blk:(bidx + 1) * blk, bidx * blk:(bidx + 1) * blk] = np.kron(np.eye(r) / r, sigma)
        assert np.max(np.abs(rot - recon)) < 1e-13
        eigs = np.sort(np.real(eigvalsh(Tk_rho)))[::-1]
        assert eigs[0] <= g / d + 1e-13
        assert np.sum(eigs[:r]) <= 1.0 + 1e-13


def test_nu_invariance_of_subgroup_bell_state():
    for kind in ["QD", "QCD"]:
        for d, k in [(4, 1), (6, 1), (6, 2), (8, 3), (9, 2)]:
            g = math.gcd(k + 1, d)
            rho_g = state_phig(d, g)
            ref = apply_closed_form(rho_g, d, 0.77, 0.0, 0.63, k=k, kind=kind)
            for nu in [0.15, 0.5, 0.85, 1.0]:
                out = apply_closed_form(rho_g, d, 0.77, nu, 0.63, k=k, kind=kind)
                assert np.max(np.abs(out - ref)) < 1e-15


def test_theorem3_mu1_qd_majorization():
    rng = np.random.default_rng(303)
    for d, k in [(3, 1), (4, 1), (5, 1), (6, 1), (6, 2)]:
        g = math.gcd(k + 1, d)
        r = d // g
        for eta, nu in [(0.6, 0.0), (0.6, 0.4), (0.6, 1.0), (0.0, 0.5)]:
            tail = (1.0 - eta) * (1.0 - nu) * g / d
            top = eta + (1.0 - eta) * nu + tail
            target = np.array([top] + [tail] * (r - 1) + [0.0] * (d * d - r))
            ct = np.cumsum(target)
            for _ in range(30):
                v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                v /= np.linalg.norm(v)
                out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, nu, eta, k=k, kind="QD")
                e = np.sort(np.real(eigvalsh(out)))[::-1]
                assert np.max(np.cumsum(e) - ct) <= 1e-12


def test_fullspace_3proj_identity_and_intersector_coherence():
    rng = np.random.default_rng(404)
    # 1. Exact full-space 3-projection factorization (eta*I + (1-eta)*A)((1-nu)*B + nu*C)
    for d, k in [(3, 1), (4, 1), (5, 1), (6, 2), (8, 1)]:
        X = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
        # Commutation of A, B, C on arbitrary full-space operator X
        AB = apply_proj_A(apply_proj_Z(X, d, k), d)
        BA = apply_proj_Z(apply_proj_A(X, d), d, k)
        AC = apply_proj_A(apply_proj_Z(X, d, -1), d)
        CA = apply_proj_Z(apply_proj_A(X, d), d, -1)
        BC = apply_proj_Z(apply_proj_Z(X, d, -1), d, k)
        CB = apply_proj_Z(apply_proj_Z(X, d, k), d, -1)
        assert np.max(np.abs(AB - BA)) < 1e-14
        assert np.max(np.abs(AC - CA)) < 1e-14
        assert np.max(np.abs(BC - CB)) < 1e-14
        for eta, nu in [(0.7, 0.25), (-0.5 / (d - 1), 0.3)]:
            rhs_inner = (1.0 - nu) * apply_proj_Z(X, d, k) + nu * apply_proj_Z(X, d, -1)
            rhs = eta * rhs_inner + (1.0 - eta) * apply_proj_A(rhs_inner, d)
            lhs = apply_closed_form(X, d, 1.0, nu, eta, k=k, kind="QCD")
            assert np.max(np.abs(lhs - rhs)) < 1e-14

    # 2. Explicit inter-sector coherence state |psi> = (|0,0> + |1,3>)/sqrt(2) in d=4, k=1:
    #    |0,0><1,3| has (a-c)+(b-e) = -1 - 3 = -4 = 0 mod 4, so Z_1 preserves it!
    d = 4
    v = np.zeros(d * d, dtype=complex)
    v[0 * d + 0] = 1.0 / math.sqrt(2.0)
    v[1 * d + 3] = 1.0 / math.sqrt(2.0)
    rho = np.outer(v, v.conj())
    out = apply_closed_form(rho, d, 1.0, 0.2, 0.7, k=1, kind="QCD")
    # Inter-sector coherence (0,0; 1,3) is NOT annihilated!
    assert abs(out[0, 1 * d + 3]) > 0.25
    # Yet Theorem 4 global bounds still hold strictly
    alpha = max(0.7, 0.2)
    eigs = np.sort(np.real(eigvalsh(out)))[::-1]
    assert eigs[0] <= alpha + (1.0 - alpha) * 0.5 + 1e-13
    assert float(np.sum(eigs ** 2)) <= 0.5 + (alpha ** 2) * 0.5 + 1e-13


def test_theorem4_mu1_qcd_lmax_purity_and_nu0_majorization():
    rng = np.random.default_rng(405)
    for d, k in [(3, 1), (4, 1), (5, 1), (6, 1), (6, 2)]:
        g = math.gcd(k + 1, d)
        r = d // g
        for eta, nu in [(0.7, 0.2), (0.5, 0.5), (0.2, 0.7), (-0.5 / (d - 1), 0.1)]:
            alpha_p = max(abs(eta), nu)
            pur_bound = g / d + (alpha_p ** 2) * (1.0 - g / d)
            lmax_bound = alpha_p + (1.0 - alpha_p) * g / d
            for _ in range(30):
                v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                v /= np.linalg.norm(v)
                out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, nu, eta, k=k, kind="QCD")
                e = np.sort(np.real(eigvalsh(out)))[::-1]
                assert e[0] <= lmax_bound + 1e-12
                assert float(np.sum(e ** 2)) <= pur_bound + 1e-12
        # nu = 0 global majorization by |Phi_g>
        out_g = apply_closed_form(state_phig(d, g), d, 1.0, 0.0, 0.65, k=k, kind="QCD")
        eg = np.sort(np.real(eigvalsh(out_g)))[::-1]
        cg = np.cumsum(eg)
        for _ in range(25):
            v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
            v /= np.linalg.norm(v)
            out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, 0.0, 0.65, k=k, kind="QCD")
            e = np.sort(np.real(eigvalsh(out)))[::-1]
            assert np.max(np.cumsum(e) - cg) <= 1e-12


def test_reflection_state_tie_and_strict_loss():
    for d, k in [(4, 1), (6, 1), (8, 1), (9, 2)]:
        assert math.gcd(k, d) == 1
        g = math.gcd(k + 1, d)
        rho_g = state_phig(d, g)
        rho_ref = state_reflection(d, k)
        # Verify |Psi_k> is maximally entangled (reduced state = I_d / d)
        rhoA = np.einsum("ikjk->ij", rho_ref.reshape(d, d, d, d))
        assert np.max(np.abs(rhoA - np.eye(d) / d)) < 1e-14
        # At mu=1, nu=0, |Psi_k> ties |Phi_g> identically in spectrum (both QD and QCD)
        for kind in ["QD", "QCD"]:
            e_g = np.sort(np.real(eigvalsh(apply_closed_form(rho_g, d, 1.0, 0.0, 0.8, k=k, kind=kind))))[::-1]
            e_r = np.sort(np.real(eigvalsh(apply_closed_form(rho_ref, d, 1.0, 0.0, 0.8, k=k, kind=kind))))[::-1]
            assert np.max(np.abs(e_g - e_r)) < 1e-13
        # For ANY mu < 1 at nu = 0, |Phi_g> strictly beats |Psi_k> (both QD and QCD)
        for kind, mu in [("QCD", 0.95), ("QD", 0.85)]:
            s_g = vn_ent_bits(apply_closed_form(rho_g, d, mu, 0.0, 0.8, k=k, kind=kind))
            s_r = vn_ent_bits(apply_closed_form(rho_ref, d, mu, 0.0, 0.8, k=k, kind=kind))
            assert s_r - s_g > 1e-3
        # At mu=1, 0 < nu < eta < 1 in QCD, |Phi_g> strictly beats |Psi_k> in Renyi-2 purity
        out_g = apply_closed_form(rho_g, d, 1.0, 0.25, 0.8, k=k, kind="QCD")
        out_r = apply_closed_form(rho_ref, d, 1.0, 0.25, 0.8, k=k, kind="QCD")
        pur_g = float(np.real(np.trace(out_g @ out_g)))
        pur_r = float(np.real(np.trace(out_r @ out_r)))
        assert pur_g - pur_r > 1e-3


def test_global_separable_and_all_me_bounds():
    rng = np.random.default_rng(505)
    for d, k in [(4, 1), (6, 1), (9, 2)]:
        g = math.gcd(k + 1, d)
        eta = 0.8 if d < 9 else 0.6
        # 1. Global separable lower bound in QD (exact: |0,0>) and QCD (concavity: (2-mu)*S_single)
        mu_qd = 0.7 if d == 4 else 0.85
        s_prod_qd = vn_ent_bits(apply_closed_form(state_phig(d, 1), d, mu_qd, 0.25, eta, k=k, kind="QD"))
        mu_qcd = 0.95
        a = (1.0 - eta) / d
        s_single = -(eta + a) * math.log2(eta + a) - (d - 1) * a * math.log2(a)
        s_sep_lb_qcd = (2.0 - mu_qcd) * s_single
        for _ in range(30):
            va = rng.normal(size=d) + 1j * rng.normal(size=d)
            vb = rng.normal(size=d) + 1j * rng.normal(size=d)
            va /= np.linalg.norm(va)
            vb /= np.linalg.norm(vb)
            v = np.kron(va, vb)
            P = np.outer(v, v.conj())
            assert vn_ent_bits(apply_closed_form(P, d, mu_qd, 0.25, eta, k=k, kind="QD")) >= s_prod_qd - 1e-12
            assert vn_ent_bits(apply_closed_form(P, d, mu_qcd, 0.0, eta, k=k, kind="QCD")) >= s_sep_lb_qcd - 1e-12

        # 2. Global ALL-ME strict majorization by |Phi_g> at nu = 0, mu < 1
        phi_d = np.zeros(d * d, dtype=complex)
        for j in range(d):
            phi_d[j * d + j] = 1.0 / math.sqrt(d)
        for kind, mu in [("QD", mu_qd), ("QCD", mu_qcd)]:
            out_g = apply_closed_form(state_phig(d, g), d, mu, 0.0, eta, k=k, kind=kind)
            eg = np.sort(np.real(eigvalsh(out_g)))[::-1]
            cg = np.cumsum(eg)
            sg = vn_ent_bits(out_g)
            for _ in range(25):
                U = random_unitary(rng, d)
                psi_me = np.kron(U, np.eye(d)) @ phi_d
                M = np.outer(psi_me, psi_me.conj())
                out_m = apply_closed_form(M, d, mu, 0.0, eta, k=k, kind=kind)
                em = np.sort(np.real(eigvalsh(out_m)))[::-1]
                assert np.max(np.cumsum(em) - cg) <= 1e-12
                assert vn_ent_bits(out_m) > sg + 1e-3


def test_theorem5_odd_coprime_lmax_and_remark_nonmajorization():
    rng = np.random.default_rng(606)
    for d, k in [(3, 1), (5, 1), (4, 2)]:
        assert math.gcd(k + 1, d) == 1
        for kind in ["QD", "QCD"]:
            for mu, eta in [(0.0, 0.7), (0.4, 0.7), (1.0, 0.7)]:
                target_lmax = (1.0 - mu) * (eta + (1.0 - eta) / d) ** 2 + mu * (eta + (1.0 - eta) / d)
                for _ in range(30):
                    v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                    v /= np.linalg.norm(v)
                    out = apply_closed_form(np.outer(v, v.conj()), d, mu, 0.0, eta, k=k, kind=kind)
                    e = np.sort(np.real(eigvalsh(out)))[::-1]
                    assert e[0] <= target_lmax + 1e-12

    # Remark 1 negative control: d=3, k=1, QD at mu=0.3, nu=0, eta=0.7
    v0 = np.array([1.0, 0.0, 0.0], dtype=complex)
    vp = np.array([1.0, 1.0, 1.0], dtype=complex) / math.sqrt(3.0)
    psi_0p = np.kron(v0, vp)
    out_00 = apply_closed_form(state_phig(3, 1), 3, 0.3, 0.0, 0.7, k=1, kind="QD")
    out_0p = apply_closed_form(np.outer(psi_0p, psi_0p.conj()), 3, 0.3, 0.0, 0.7, k=1, kind="QD")
    e00 = np.sort(np.real(eigvalsh(out_00)))[::-1]
    e0p = np.sort(np.real(eigvalsh(out_0p)))[::-1]
    assert np.cumsum(e0p)[4] - np.cumsum(e00)[4] > 0.019
    assert vn_ent_bits(out_0p) > vn_ent_bits(out_00) + 0.06


def test_negative_eta_r1_r2_r3_boundaries():
    # r = 1 (d=4, k=3, g=4): |Phi_g> = |Phi_d>, pure output at mu=1
    out_r1 = apply_closed_form(state_phig(4, 4), 4, 1.0, 0.2, -0.2, k=3, kind="QCD")
    e_r1 = np.sort(np.real(eigvalsh(out_r1)))[::-1]
    assert abs(e_r1[0] - 1.0) < 1e-14

    # r = 2 (d=4, k=1, g=2), negative eta = -1/6
    eta = -1.0 / 6.0
    # nu = 1/12 < |eta|: |Phi_2> attains BOTH purity and lmax bound
    nu_lo = 1.0 / 12.0
    alpha_lo = abs(eta)
    out_g_lo = apply_closed_form(state_phig(4, 2), 4, 1.0, nu_lo, eta, k=1, kind="QCD")
    eg_lo = np.sort(np.real(eigvalsh(out_g_lo)))[::-1]
    assert abs(eg_lo[0] - (alpha_lo + (1.0 - alpha_lo) * 0.5)) < 1e-14
    assert abs(float(np.sum(eg_lo ** 2)) - (0.5 + (alpha_lo ** 2) * 0.5)) < 1e-14
    # nu = 1/3 > |eta|: |Phi_4> attains BOTH purity and lmax, while |Phi_2> strictly does NOT
    nu_hi = 1.0 / 3.0
    alpha_hi = nu_hi
    out_d_hi = apply_closed_form(state_phig(4, 4), 4, 1.0, nu_hi, eta, k=1, kind="QCD")
    out_g_hi = apply_closed_form(state_phig(4, 2), 4, 1.0, nu_hi, eta, k=1, kind="QCD")
    ed_hi = np.sort(np.real(eigvalsh(out_d_hi)))[::-1]
    eg_hi = np.sort(np.real(eigvalsh(out_g_hi)))[::-1]
    assert abs(ed_hi[0] - (alpha_hi + (1.0 - alpha_hi) * 0.5)) < 1e-14
    assert eg_hi[0] < ed_hi[0] - 0.05

    # r = 3 (d=6, k=1, g=2), negative eta = -1/10, nu = 0:
    # |Phi_2> attains purity bound, NOT lmax bound; crosses |Phi_6> at nu = |eta|/(r-1) = 1/20
    eta3 = -0.1
    out_g3 = apply_closed_form(state_phig(6, 2), 6, 1.0, 0.0, eta3, k=1, kind="QCD")
    eg3 = np.sort(np.real(eigvalsh(out_g3)))[::-1]
    assert abs(float(np.sum(eg3 ** 2)) - (1.0 / 3.0 + (eta3 ** 2) * (2.0 / 3.0))) < 1e-14
    assert abs(eg3[0] - (1.0 - eta3) / 3.0) < 1e-14
    assert eg3[0] < abs(eta3) + (1.0 - abs(eta3)) / 3.0 - 0.03
    out_d3_cross = apply_closed_form(state_phig(6, 6), 6, 1.0, abs(eta3) / 2.0, eta3, k=1, kind="QCD")
    assert abs(np.max(np.real(eigvalsh(out_d3_cross))) - eg3[0]) < 1e-14


def test_zero_float_and_hp_certificates_exist_and_agree():
    with open(os.path.join(ROOT, "certs", "zero_float_cert.json"), "r", encoding="utf-8") as f:
        zf = json.load(f)
    with open(os.path.join(ROOT, "certs", "hp_results.json"), "r", encoding="utf-8") as f:
        hp = json.load(f)
    assert zf["ast_audit"] == [0, 0, 0]
    assert zf["majorization_checks"] == 484
    assert len(zf["entropy_gap_certificates"]) == len(hp["table1_counterexamples"]) == 16
    assert len(hp["table2_kdc_eta08_crossovers"]) == 7
    for r_zf, r_hp in zip(zf["entropy_gap_certificates"], hp["table1_counterexamples"]):
        assert (r_zf["kind"], r_zf["d"], r_zf["k"], r_zf["g"], r_zf["mu"], r_zf["nu"], r_zf["eta"]) == (
            r_hp["kind"], r_hp["d"], r_hp["k"], r_hp["g"], r_hp["mu"], r_hp["nu"], r_hp["eta"]
        )
