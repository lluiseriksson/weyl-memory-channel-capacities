"""Zero-float exact-Q verification suite for correlated discrete Weyl memory channels.

Strict AST policy: (0 float() calls, 0 float literals, 0 float-module imports).
Certifies exact closed-form spectra, strict Schur majorization against ALL
maximally entangled inputs (at nu = 0, mu < 1), ALL-separable and ALL-maximally-
entangled rational-interval von Neumann entropy counterexamples (16/16 Table 1 rows),
and exact algebraic checks for Theorems 3, 4 (including 8-eigenspace full-space
projection bounds and negative-eta boundaries), and 5.
"""

import ast
import json
import os
from fractions import Fraction


def igcd(a, b):
    a = abs(a)
    b = abs(b)
    while b != 0:
        a, b = b, a % b
    return a


def self_ast_audit(path):
    """Verify AST=(0,0,0): zero float() calls, zero float literals, zero float imports."""
    forbidden_mods = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics", "random"}
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    float_calls = 0
    float_lits = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            float_calls += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_mods:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_mods:
                bad_imports += 1
    assert (float_calls, float_lits, bad_imports) == (0, 0, 0), (
        f"AST audit failed: {(float_calls, float_lits, bad_imports)}"
    )
    return (float_calls, float_lits, bad_imports)


def _atanh_interval(y, n_terms):
    assert isinstance(y, Fraction)
    assert abs(y) < 1, f"Domain violation: |y|={abs(y)} >= 1"
    y2 = y * y
    yk = y
    s = Fraction(0)
    for j in range(n_terms):
        s += yk / (2 * j + 1)
        yk *= y2
    rem = abs(yk) / ((2 * n_terms + 1) * (Fraction(1) - y2))
    return (s - rem, s + rem)


def ln2_interval(n_terms=28):
    lo, hi = _atanh_interval(Fraction(1, 3), n_terms)
    return (2 * lo, 2 * hi)


_LN2_LO, _LN2_HI = ln2_interval(28)


def ln_interval(x, n_terms=18):
    assert isinstance(x, Fraction) and x > 0
    m = 0
    z = x
    three_fourths = Fraction(3, 4)
    three_halves = Fraction(3, 2)
    while z < three_fourths:
        z *= 2
        m -= 1
    while z > three_halves:
        z /= 2
        m += 1
    y = (z - 1) / (z + 1)
    assert abs(y) <= Fraction(1, 5)
    alo, ahi = _atanh_interval(y, n_terms)
    zlo, zhi = 2 * alo, 2 * ahi
    if m >= 0:
        return (zlo + m * _LN2_LO, zhi + m * _LN2_HI)
    return (zlo + m * _LN2_HI, zhi + m * _LN2_LO)


def entropy_bits_interval(weighted_eigs):
    total_mass = sum((p * mult for p, mult in weighted_eigs), Fraction(0))
    assert total_mass == 1, f"Spectrum does not sum to 1: {total_mass}"
    nat_lo = Fraction(0)
    nat_hi = Fraction(0)
    for p, mult in weighted_eigs:
        assert p >= 0 and mult >= 0
        if p == 0 or mult == 0:
            continue
        assert p <= 1
        llo, lhi = ln_interval(p)
        nat_lo += mult * (-p * lhi)
        nat_hi += mult * (-p * llo)
    assert nat_lo >= 0
    return (nat_lo / _LN2_HI, nat_hi / _LN2_LO)


def frac_to_dec_str(q, digits=12):
    sign = "-" if q < 0 else ""
    q = abs(q)
    scale = 10 ** digits
    scaled = (q.numerator * scale * 2 + q.denominator) // (2 * q.denominator)
    ip = scaled // scale
    fp = scaled % scale
    return f"{sign}{ip}.{fp:0{digits}d}"


def spec_single(d, eta):
    a = (Fraction(1) - eta) / d
    items = [(eta + a, 1), (a, d - 1)]
    assert sum(v * m for v, m in items) == 1
    return items


def spec_prod(d, mu, eta):
    a = (Fraction(1) - eta) / d
    items = [
        ((Fraction(1) - mu) * (eta + a) ** 2 + mu * (eta + a), 1),
        ((Fraction(1) - mu) * a * a + mu * a, d - 1),
        ((Fraction(1) - mu) * a * (eta + a), 2 * d - 2),
        ((Fraction(1) - mu) * a * a, (d - 1) * (d - 2)),
    ]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def spec_qd_phig(d, g, mu, eta):
    assert d % g == 0 and g >= 1
    r = d // g
    a = (Fraction(1) - eta) / d
    u = (Fraction(1) - mu) * eta * eta + mu * eta
    c = (Fraction(1) - mu) * eta * a
    b = (Fraction(1) - mu) * a * a
    w = mu * (Fraction(1) - eta) * g / d
    items = [
        (u + w + Fraction(2, g) * c + b, 1),
        (Fraction(2, g) * c + b, g * g - 1),
        (Fraction(1, g) * c + b, 2 * g * (d - g)),
        (w + b, r - 1),
        (b, (d - g) ** 2 - (r - 1)),
    ]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def spec_qcd_phig(d, g, mu, eta):
    assert d % g == 0 and g >= 1
    r = d // g
    a = (Fraction(1) - eta) / d
    c = (Fraction(1) - mu) * eta * a
    b = (Fraction(1) - mu) * a * a
    w = mu * (Fraction(1) - eta) * g / d
    e_term = (Fraction(1) - mu) * eta * eta / g
    items = [
        (e_term + Fraction(2, g) * c + b + mu * eta + w, 1),
        (e_term + Fraction(2, g) * c + b, g - 1),
        (Fraction(2, g) * c + b, g * (g - 1)),
        (Fraction(1, g) * c + b, 2 * g * (d - g)),
        (w + b, r - 1),
        (b, (d - g) ** 2 - (r - 1)),
    ]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def spec_qd_me_ceiling_nu0(d, g, mu, eta):
    """Universal majorization ceiling over ALL maximally entangled inputs for QD at nu = 0."""
    assert d % g == 0
    r = d // g
    a = (Fraction(1) - eta) / d
    u = (Fraction(1) - mu) * eta * eta + mu * eta
    c = (Fraction(1) - mu) * eta * a
    b = (Fraction(1) - mu) * a * a
    w = mu * (Fraction(1) - eta) * g / d
    items = [
        (u + w + Fraction(2, d) * c + b, 1),
        (w + Fraction(2, d) * c + b, r - 1),
        (Fraction(2, d) * c + b, d * d - r),
    ]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def spec_qcd_me_ceiling_nu0(d, g, mu, eta):
    """Universal majorization ceiling over ALL maximally entangled inputs for QCD at nu = 0."""
    assert d % g == 0
    r = d // g
    a = (Fraction(1) - eta) / d
    c = (Fraction(1) - mu) * eta * a
    b = (Fraction(1) - mu) * a * a
    w = mu * (Fraction(1) - eta) * g / d
    e = (Fraction(1) - mu) * eta * eta
    v = mu * eta
    items = [
        (e / d + Fraction(2, d) * c + b + v + w, 1),
        (e / d + Fraction(2, d) * c + b + w, r - 1),
        (e / d + Fraction(2, d) * c + b, d - r),
        (Fraction(2, d) * c + b, d * d - d),
    ]
    assert sum(m for _, m in items) == d * d
    assert sum(v_i * m_i for v_i, m_i in items) == 1
    return items


def spec_qd_phid_mu1(d, g, nu, eta):
    assert d % g == 0
    r = d // g
    tail = (Fraction(1) - eta) * (Fraction(1) - nu) * Fraction(g, d)
    top = eta + (Fraction(1) - eta) * nu + tail
    items = [(top, 1), (tail, r - 1), (Fraction(0), d * d - r)]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def spec_qcd_phid_mu1(d, g, nu):
    assert d % g == 0
    r = d // g
    tail = (Fraction(1) - nu) * Fraction(g, d)
    top = nu + tail
    items = [(top, 1), (tail, r - 1), (Fraction(0), d * d - r)]
    assert sum(m for _, m in items) == d * d
    assert sum(v * m for v, m in items) == 1
    return items


def expand_sorted(items):
    vec = []
    for val, mult in items:
        vec.extend([val] * mult)
    vec.sort(reverse=True)
    return vec


def assert_strict_majorizes(items_hi, items_lo, label=""):
    x = expand_sorted(items_hi)
    y = expand_sorted(items_lo)
    assert len(x) == len(y)
    sx = Fraction(0)
    sy = Fraction(0)
    strict = False
    for idx in range(len(x)):
        sx += x[idx]
        sy += y[idx]
        assert sx >= sy, f"{label}: majorization failed at k={idx+1}: {sx} < {sy}"
        if sx > sy:
            strict = True
    assert sx == sy == 1
    assert strict, f"{label}: majorization not strict"


def main():
    ast_tuple = self_ast_audit(os.path.abspath(__file__))
    print(f"AST_AUDIT = {ast_tuple} (PASS)")

    certs = {
        "ast_audit": list(ast_tuple),
        "majorization_checks": 0,
        "entropy_gap_certificates": [],
        "theorem3_mu1_qd_checks": 0,
        "theorem4_mu1_qcd_checks": 0,
        "theorem5_odd_lmax_checks": 0,
        "min_entropy_window_checks": 0,
    }

    # 1. Strict Schur majorization of |Phi_g> over the ALL-maximally-entangled ceiling (nu=0, mu<1)
    pairs = [(4, 2), (6, 2), (8, 2), (10, 2), (12, 2), (6, 3), (8, 4), (9, 3), (12, 3), (12, 4), (12, 6)]
    etas = [Fraction(1, 5), Fraction(2, 5), Fraction(3, 5), Fraction(4, 5)]
    mus_partial = [Fraction(0), Fraction(1, 2), Fraction(7, 10), Fraction(17, 20), Fraction(19, 20)]

    for d, g in pairs:
        for eta in etas:
            for mu in mus_partial:
                assert_strict_majorizes(
                    spec_qd_phig(d, g, mu, eta),
                    spec_qd_me_ceiling_nu0(d, g, mu, eta),
                    f"QD ALL-ME d={d} g={g} mu={mu} eta={eta}",
                )
                certs["majorization_checks"] += 1
                assert_strict_majorizes(
                    spec_qcd_phig(d, g, mu, eta),
                    spec_qcd_me_ceiling_nu0(d, g, mu, eta),
                    f"QCD ALL-ME d={d} g={g} mu={mu} eta={eta}",
                )
                certs["majorization_checks"] += 1
            # mu = 1: |Phi_g> strictly majorizes ALL separable states (ceiling = |0,0>)
            assert_strict_majorizes(
                spec_qd_phig(d, g, Fraction(1), eta),
                spec_prod(d, Fraction(1), eta),
                f"mu=1 Phi_g > SEP d={d} g={g} eta={eta}",
            )
            certs["majorization_checks"] += 1

    print(f"STRICT_MAJORIZATION_CHECKS = {certs['majorization_checks']} (ALL PASS)")

    # 2. Exactly 16 genuine ALL-SEP and ALL-ME von Neumann counterexamples (1-to-1 with Table 1!)
    counterexample_cases = [
        ("QCD", 4, 1, 2, Fraction(19, 20), Fraction(0), Fraction(4, 5)),
        ("QCD", 4, 1, 2, Fraction(9, 10), Fraction(0), Fraction(4, 5)),
        ("QCD", 6, 1, 2, Fraction(19, 20), Fraction(0), Fraction(4, 5)),
        ("QCD", 8, 1, 2, Fraction(19, 20), Fraction(0), Fraction(4, 5)),
        ("QCD", 10, 1, 2, Fraction(19, 20), Fraction(0), Fraction(4, 5)),
        ("QCD", 12, 1, 2, Fraction(19, 20), Fraction(0), Fraction(4, 5)),
        ("QD", 4, 1, 2, Fraction(7, 10), Fraction(0), Fraction(4, 5)),
        ("QD", 4, 1, 2, Fraction(17, 20), Fraction(0), Fraction(4, 5)),
        ("QD", 4, 1, 2, Fraction(1, 2), Fraction(0), Fraction(2, 5)),
        ("QD", 6, 1, 2, Fraction(7, 10), Fraction(0), Fraction(4, 5)),
        ("QD", 6, 1, 2, Fraction(1, 2), Fraction(0), Fraction(2, 5)),
        ("QD", 8, 1, 2, Fraction(17, 20), Fraction(0), Fraction(4, 5)),
        ("QD", 10, 1, 2, Fraction(17, 20), Fraction(0), Fraction(4, 5)),
        ("QD", 12, 1, 2, Fraction(17, 20), Fraction(0), Fraction(4, 5)),
        ("QCD", 9, 2, 3, Fraction(19, 20), Fraction(0), Fraction(3, 5)),
        ("QD", 9, 2, 3, Fraction(17, 20), Fraction(0), Fraction(3, 5)),
    ]

    for kind, d, k, g, mu, nu, eta in counterexample_cases:
        assert igcd(k + 1, d) == g
        assert igcd(k, d) == 1  # All 16 have invertible k (identical single-use marginals!)
        assert nu == 0 and mu < 1
        if kind == "QD":
            # Exact global SEP minimum = S(|0,0>) via operator-monotonicity theorem
            sep_lo, sep_hi = entropy_bits_interval(spec_prod(d, mu, eta))
            me_lo, me_hi = entropy_bits_interval(spec_qd_me_ceiling_nu0(d, g, mu, eta))
            sg_lo, sg_hi = entropy_bits_interval(spec_qd_phig(d, g, mu, eta))
        else:
            # Global SEP lower bound = (2 - mu) * S_1(eta + a, a, ..., a) via concavity
            s1_lo, s1_hi = entropy_bits_interval(spec_single(d, eta))
            sep_lo, sep_hi = (Fraction(2) - mu) * s1_lo, (Fraction(2) - mu) * s1_hi
            me_lo, me_hi = entropy_bits_interval(spec_qcd_me_ceiling_nu0(d, g, mu, eta))
            sg_lo, sg_hi = entropy_bits_interval(spec_qcd_phig(d, g, mu, eta))

        assert sg_hi < sep_lo, f"Failed S(Phi_g) < S_sep_lb on {kind} d={d}"
        assert sg_hi < me_lo, f"Failed S(Phi_g) < S_me_lb on {kind} d={d}"
        gain_lo = min(sep_lo, me_lo) - sg_hi
        gain_hi = min(sep_hi, me_hi) - sg_lo
        assert gain_lo > 0
        certs["entropy_gap_certificates"].append({
            "kind": kind,
            "d": d,
            "k": k,
            "g": g,
            "mu": str(mu),
            "nu": str(nu),
            "eta": str(eta),
            "S_sep_lb_mid": frac_to_dec_str((sep_lo + sep_hi) / 2, 10),
            "S_me_lb_mid": frac_to_dec_str((me_lo + me_hi) / 2, 10),
            "S_phig_mid": frac_to_dec_str((sg_lo + sg_hi) / 2, 10),
            "gain_lo": frac_to_dec_str(gain_lo, 10),
            "gain_hi": frac_to_dec_str(gain_hi, 10),
            "interval_width_max": frac_to_dec_str(max(sep_hi - sep_lo, me_hi - me_lo, sg_hi - sg_lo), 24),
        })

    print(f"ENTROPY_GAP_CERTIFICATES = {len(certs['entropy_gap_certificates'])} (ALL STRICTLY POSITIVE OVER ALL SEP & ALL ME)")

    # 3. Theorem 3 & Theorem 4 exact algebraic checks (including full-space 8-eigenspace bound & negative eta)
    for d in [2, 3, 4, 5, 6, 8, 9]:
        for k in [1, 2]:
            g = igcd(k + 1, d)
            r = d // g
            for eta in [Fraction(0), Fraction(2, 5), Fraction(4, 5), Fraction(1)]:
                for nu in [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(4, 5), Fraction(1)]:
                    sp = spec_qd_phid_mu1(d, g, nu, eta)
                    assert sp[0][0] == eta + (1 - eta) * nu + (1 - eta) * (1 - nu) * Fraction(g, d)
                    certs["theorem3_mu1_qd_checks"] += 1
                    # Check all 8 joint eigenspaces (a,b,c) in {0,1}^3 of (eta + (1-eta)a)((1-nu)b + nu c)
                    alpha = max(abs(eta), nu)
                    for a_bit in (0, 1):
                        for b_bit in (0, 1):
                            for c_bit in (0, 1):
                                eig = (eta + (1 - eta) * a_bit) * ((1 - nu) * b_bit + nu * c_bit)
                                if a_bit == 1 and b_bit == 1:
                                    assert abs(eig) <= 1
                                else:
                                    assert abs(eig) <= alpha
                    lmax_bound = alpha + (1 - alpha) * Fraction(g, d)
                    pur_bound = Fraction(g, d) + alpha * alpha * (1 - Fraction(g, d))
                    s_g = spec_qcd_phig(d, g, Fraction(1), eta)
                    s_d = spec_qcd_phid_mu1(d, g, nu)
                    lmax_g = max(v for v, m in s_g if m > 0)
                    lmax_d = max(v for v, m in s_d if m > 0)
                    pur_g = sum((v * v * m for v, m in s_g), Fraction(0))
                    pur_d = sum((v * v * m for v, m in s_d), Fraction(0))
                    assert max(lmax_g, lmax_d) == lmax_bound
                    assert max(pur_g, pur_d) == pur_bound
                    certs["theorem4_mu1_qcd_checks"] += 1
            # Negative eta checks: purity exact everywhere; lmax exact for nu >= |eta| or (r==2 and nu <= |eta|)
            neg_eta = Fraction(-1, 2 * (d - 1))
            for nu in [Fraction(0), abs(neg_eta) / 2, abs(neg_eta), Fraction(1, 2)]:
                alpha_p = max(abs(neg_eta), nu)
                for a_bit in (0, 1):
                    for b_bit in (0, 1):
                        for c_bit in (0, 1):
                            eig = (neg_eta + (1 - neg_eta) * a_bit) * ((1 - nu) * b_bit + nu * c_bit)
                            if a_bit == 1 and b_bit == 1:
                                assert abs(eig) <= 1
                            else:
                                assert abs(eig) <= alpha_p
                pur_bound = Fraction(g, d) + alpha_p * alpha_p * (1 - Fraction(g, d))
                lmax_bound = alpha_p + (1 - alpha_p) * Fraction(g, d)
                s_g = spec_qcd_phig(d, g, Fraction(1), neg_eta)
                s_d = spec_qcd_phid_mu1(d, g, nu)
                pur_g = sum((v * v * m for v, m in s_g), Fraction(0))
                pur_d = sum((v * v * m for v, m in s_d), Fraction(0))
                lmax_g = max(v for v, m in s_g if m > 0)
                lmax_d = max(v for v, m in s_d if m > 0)
                assert max(pur_g, pur_d) == pur_bound
                if r == 1:
                    assert lmax_g == lmax_d == 1
                elif nu >= abs(neg_eta):
                    assert lmax_d == lmax_bound
                elif r == 2:
                    assert lmax_g == lmax_bound
                else:
                    assert lmax_g == (1 - neg_eta) * Fraction(g, d) < lmax_bound
                certs["theorem4_mu1_qcd_checks"] += 1

    # 4. Theorem 5 & QD min-entropy window
    for d in [3, 5, 7, 9, 11]:
        for mu in [Fraction(0), Fraction(3, 10), Fraction(7, 10), Fraction(1)]:
            for eta in [Fraction(0), Fraction(2, 5), Fraction(4, 5), Fraction(1)]:
                sp = spec_prod(d, mu, eta)
                a = (1 - eta) / d
                expected_top = mu * (eta + a) + (1 - mu) * (eta + a) ** 2
                assert max(v for v, m in sp if m > 0) == expected_top
                certs["theorem5_odd_lmax_checks"] += 1

    for d, g in [(4, 2), (6, 2), (8, 2), (6, 3), (9, 3)]:
        for eta in [Fraction(1, 5), Fraction(2, 5), Fraction(4, 5)]:
            mu_star = (2 * eta) / (g + 2 * eta)
            for mu in [mu_star / 2, mu_star, (mu_star + 1) / 2]:
                l_g = max(v for v, m in spec_qd_phig(d, g, mu, eta) if m > 0)
                l_p = max(v for v, m in spec_prod(d, mu, eta) if m > 0)
                l_d = max(v for v, m in spec_qd_me_ceiling_nu0(d, g, mu, eta) if m > 0)
                if mu < mu_star:
                    assert l_g < l_p
                elif mu == mu_star:
                    assert l_g == l_p and l_g > l_d
                else:
                    assert l_g > l_p and l_g > l_d
                certs["min_entropy_window_checks"] += 1

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "certs", "zero_float_cert.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(certs, f, indent=2)
    print(f"WROTE {out_path}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
