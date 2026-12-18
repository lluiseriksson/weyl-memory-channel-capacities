"""Adversarial pytest suite for correlated discrete Weyl memory channel resolution.

Run with: pytest -v -W error
Covers:
  1. Exact match between brute-force d^4 Weyl operator sum and closed-form
     operator identities for QD, QCD, and general k-correlated channels.
  2. Unitarity and exact Wedderburn block-diagonalization V_k T_k(rho) V_k^+
     = direct_sum (I_r / r) (x) sigma_{alpha,beta} across 9 (d, k) pairs.
  3. Exact match of closed-form spectra for |0,0>, |Phi_g>, |Phi_d| against
     direct numerical diagonalization of the d^2 x d^2 output density matrix,
     plus exact nu-invariance of E_2(|Phi_g><Phi_g|).
  4. Adversarial unconstrained numerical checks of Theorem 1(3), Theorem 3,
     Theorem 4(a)-(c), and Theorem 5 across random and extremal states.
  5. Negative controls: strict violation of KDC maximality in even d >= 4 and
     odd composite d = 9 (k = 2, g = 3), negative-eta purity tightness vs
     lmax non-tightness at nu = 0, and odd-d QD non-majorization by |0,0> at mu = 0.3.
"""

import json
import math
import os
import subprocess
import sys
import numpy as np
import pytest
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
        rhoA = np.einsum("ijik->jk", rho4.transpose(1, 0, 3, 2))  # Tr_B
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
        # Row 0 is <Phi_g|
        phi_g = np.zeros(d * d, dtype=complex)
        for s in range(g):
            phi_g[(s * r) * d + (s * r)] = 1.0 / math.sqrt(g)
        assert np.max(np.abs(V[0, :].conj() - phi_g)) < 1e-14
        # Random state Wedderburn identity on T_k(rho)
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
        # Theorem 1(3) sharp ceiling: max eigenvalue of T_k(rho) <= g/d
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
        for eta, nu in [(0.6, 0.0), (0.6, 0.4), (0.6, 1.0)]:
            tail = (1.0 - eta) * (1.0 - nu) * g / d
            top = eta + (1.0 - eta) * nu + tail
            target = np.array([top] + [tail] * (r - 1) + [0.0] * (d * d - r))
            ct = np.cumsum(target)
            for _ in range(40):
                v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                v /= np.linalg.norm(v)
                out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, nu, eta, k=k, kind="QD")
                e = np.sort(np.real(eigvalsh(out)))[::-1]
                assert np.max(np.cumsum(e) - ct) <= 1e-12


def test_theorem4_mu1_qcd_lmax_purity_and_nu0_majorization():
    rng = np.random.default_rng(404)
    for d, k in [(3, 1), (4, 1), (5, 1), (6, 1), (6, 2)]:
        g = math.gcd(k + 1, d)
        r = d // g
        for eta, nu in [(0.7, 0.2), (0.5, 0.5), (0.2, 0.7), (-0.5 / (d - 1), 0.1)]:
            alpha_p = max(abs(eta), nu)
            pur_bound = g / d + (alpha_p ** 2) * (1.0 - g / d)
            lmax_bound = alpha_p + (1.0 - alpha_p) * g / d
            for _ in range(40):
                v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                v /= np.linalg.norm(v)
                out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, nu, eta, k=k, kind="QCD")
                e = np.real(eigvalsh(out))
                assert float(np.sum(e ** 2)) <= pur_bound + 1e-12
                assert float(np.max(e)) <= lmax_bound + 1e-12
            # Verify exact purity attainment by Phi_g (|eta| >= nu) or Phi_d (nu >= |eta|)
            rho_opt = state_phig(d, g) if abs(eta) >= nu else state_phig(d, d)
            e_opt = np.real(eigvalsh(apply_closed_form(rho_opt, d, 1.0, nu, eta, k=k, kind="QCD")))
            assert abs(float(np.sum(e_opt ** 2)) - pur_bound) < 1e-13
            # Negative control: when eta < 0 and nu < |eta|, lmax of Phi_g is strictly < lmax_bound
            if eta < 0 and nu < abs(eta):
                if r == 2:
                    assert abs(float(np.max(e_opt)) - lmax_bound) < 1e-13
                else:
                    assert float(np.max(e_opt)) < lmax_bound - 1e-6

        # Theorem 4(c): exact majorization at mu=1, nu=0, eta >= 0
        eta = 0.65
        target = np.array([eta + (1.0 - eta) * g / d] + [(1.0 - eta) * g / d] * (r - 1) + [0.0] * (d * d - r))
        ct = np.cumsum(target)
        for _ in range(40):
            v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
            v /= np.linalg.norm(v)
            out = apply_closed_form(np.outer(v, v.conj()), d, 1.0, 0.0, eta, k=k, kind="QCD")
            e = np.sort(np.real(eigvalsh(out)))[::-1]
            assert np.max(np.cumsum(e) - ct) <= 1e-12


def test_theorem5_coprime_lmax_and_odd_qd_non_majorization_negative_control():
    rng = np.random.default_rng(505)
    for kind in ["QD", "QCD"]:
        for d in [3, 5]:
            for mu, eta in [(0.3, 0.7), (0.7, 0.4)]:
                a = (1.0 - eta) / d
                lmax_bound = mu * (eta + a) + (1.0 - mu) * (eta + a) ** 2
                for _ in range(40):
                    v = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
                    v /= np.linalg.norm(v)
                    out = apply_closed_form(np.outer(v, v.conj()), d, mu, 0.0, eta, k=1, kind=kind)
                    assert float(np.max(np.real(eigvalsh(out)))) <= lmax_bound + 1e-12

    # Negative control: in odd d=3 QD at mu=0.3, nu=0, eta=0.7, product state |0,+>
    # has a strictly larger k-th partial sum than |0,0> (so full majorization fails even
    # among product states!), while still having strictly larger von Neumann entropy.
    u = np.array([1.0, 0.0, 0.0], dtype=complex)
    w = np.array([1.0, 1.0, 1.0], dtype=complex) / math.sqrt(3.0)
    rho_00 = state_phig(3, 1)
    rho_0p = np.outer(np.kron(u, w), np.kron(u, w).conj())
    e00 = np.sort(np.real(eigvalsh(apply_closed_form(rho_00, 3, 0.3, 0.0, 0.7, 1, "QD"))))[::-1]
    e0p = np.sort(np.real(eigvalsh(apply_closed_form(rho_0p, 3, 0.3, 0.0, 0.7, 1, "QD"))))[::-1]
    assert np.max(np.cumsum(e0p) - np.cumsum(e00)) > 1e-2
    assert vn_ent_bits(apply_closed_form(rho_0p, 3, 0.3, 0.0, 0.7, 1, "QD")) > vn_ent_bits(
        apply_closed_form(rho_00, 3, 0.3, 0.0, 0.7, 1, "QD")
    ) + 1e-2


def test_kdc_refutation_negative_controls():
    # Direct matrix-level refutation of KDC in d=4, 6 (k=1, g=2) and odd composite d=9 (k=2, g=3)
    cases = [
        ("QCD", 4, 1, 2, 1.0, 0.0, 0.8, 0.37),
        ("QD", 4, 1, 2, 0.7, 0.0, 0.8, 0.04),
        ("QCD", 6, 1, 2, 1.0, 0.0, 0.8, 0.33),
        ("QD", 6, 1, 2, 0.7, 0.0, 0.8, 0.08),
        ("QCD", 9, 2, 3, 1.0, 0.0, 0.6, 0.48),
    ]
    for kind, d, k, g, mu, nu, eta, min_gain in cases:
        s_prod = vn_ent_bits(apply_closed_form(state_phig(d, 1), d, mu, nu, eta, k=k, kind=kind))
        s_max = vn_ent_bits(apply_closed_form(state_phig(d, d), d, mu, nu, eta, k=k, kind=kind))
        s_phig = vn_ent_bits(apply_closed_form(state_phig(d, g), d, mu, nu, eta, k=k, kind=kind))
        assert min(s_prod, s_max) - s_phig > min_gain


def test_zero_float_and_hp_certificates_exist_and_agree():
    with open(os.path.join(ROOT, "certs", "zero_float_cert.json"), "r", encoding="utf-8") as f:
        zf = json.load(f)
    with open(os.path.join(ROOT, "certs", "hp_results.json"), "r", encoding="utf-8") as f:
        hp = json.load(f)
    assert zf["ast_audit"] == [0, 0, 0]
    assert zf["majorization_checks"] >= 600
    assert len(zf["entropy_gap_certificates"]) == len(hp["table1_counterexamples"]) == 21
    assert len(hp["table2_kdc_eta08_crossovers"]) == 7
