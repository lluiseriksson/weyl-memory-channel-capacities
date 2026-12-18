"""50-digit mpmath high-precision verification and benchmark table generator.

Cross-checks all 16 genuine ALL-SEP & ALL-ME rational-interval counterexamples in
certs/zero_float_cert.json (1-to-1 with Table 1), computes Table 2 crossover
thresholds at eta = 0.8, nu = 0, verifies the asymptotic expansion (1-eta)log2(g)
+ ((g-1)(1-eta)/d)log2(d) + O(1/d), and writes certs/hp_results.json.
"""

import json
import os
from fractions import Fraction
import mpmath as mp

mp.mp.dps = 50


def mpf_from_frac(q):
    return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def ent_bits(items):
    tot = mp.mpf(0)
    s = mp.mpf(0)
    ln2 = mp.log(2)
    for v, m in items:
        v = mp.mpf(v)
        tot += m * v
        if v > 0 and m > 0:
            s -= m * v * mp.log(v) / ln2
    assert abs(tot - 1) < mp.mpf("1e-45"), f"Trace mismatch: {tot}"
    return s


def spec_single_mp(d, eta):
    di = int(d)
    a = (1 - eta) / mp.mpf(di)
    return [(eta + a, 1), (a, di - 1)]


def spec_prod_mp(d, mu, eta):
    di = int(d)
    d = mp.mpf(di); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    return [
        ((1 - mu) * (eta + a) ** 2 + mu * (eta + a), 1),
        ((1 - mu) * a * a + mu * a, di - 1),
        ((1 - mu) * a * (eta + a), 2 * di - 2),
        ((1 - mu) * a * a, (di - 1) * (di - 2)),
    ]


def spec_qd_phig_mp(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d; u = (1 - mu) * eta * eta + mu * eta
    c = (1 - mu) * eta * a; b = (1 - mu) * a * a; w = mu * (1 - eta) * g / d
    return [
        (u + w + (2 / g) * c + b, 1),
        ((2 / g) * c + b, gi * gi - 1),
        ((1 / g) * c + b, 2 * gi * (di - gi)),
        (w + b, ri - 1),
        (b, (di - gi) ** 2 - (ri - 1)),
    ]


def spec_qcd_phig_mp(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d; c = (1 - mu) * eta * a; b = (1 - mu) * a * a
    w = mu * (1 - eta) * g / d; e_term = (1 - mu) * eta * eta / g
    return [
        (e_term + (2 / g) * c + b + mu * eta + w, 1),
        (e_term + (2 / g) * c + b, gi - 1),
        ((2 / g) * c + b, gi * (gi - 1)),
        ((1 / g) * c + b, 2 * gi * (di - gi)),
        (w + b, ri - 1),
        (b, (di - gi) ** 2 - (ri - 1)),
    ]


def spec_qd_me_ceiling_nu0_mp(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d; u = (1 - mu) * eta * eta + mu * eta
    c = (1 - mu) * eta * a; b = (1 - mu) * a * a; w = mu * (1 - eta) * g / d
    return [
        (u + w + (2 / d) * c + b, 1),
        (w + (2 / d) * c + b, ri - 1),
        ((2 / d) * c + b, di * di - ri),
    ]


def spec_qcd_me_ceiling_nu0_mp(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d; c = (1 - mu) * eta * a; b = (1 - mu) * a * a
    w = mu * (1 - eta) * g / d; e = (1 - mu) * eta * eta; v = mu * eta
    return [
        (e / d + (2 / d) * c + b + v + w, 1),
        (e / d + (2 / d) * c + b + w, ri - 1),
        (e / d + (2 / d) * c + b, di - ri),
        ((2 / d) * c + b, di * di - di),
    ]


def spec_qcd_phid_nu0_mp(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d; c = (1 - mu) * eta * a; b = (1 - mu) * a * a
    e_term = (1 - mu) * eta * eta / d
    return [
        (e_term + (2 / d) * c + b + mu * g / d, ri),
        (e_term + (2 / d) * c + b, di - ri),
        ((2 / d) * c + b, di * di - di),
    ]


def bisect_root(fn, lo, hi, tol=mp.mpf("1e-40")):
    flo = fn(lo)
    fhi = fn(hi)
    if flo * fhi > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        fmid = fn(mid)
        if abs(hi - lo) < tol:
            return mid
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return (lo + hi) / 2


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "certs", "zero_float_cert.json"), "r", encoding="utf-8") as f:
        zf = json.load(f)

    table1_rows = []
    for row in zf["entropy_gap_certificates"]:
        kind = row["kind"]
        d = row["d"]
        k = row["k"]
        g = row["g"]
        mu = mpf_from_frac(Fraction(row["mu"]))
        eta = mpf_from_frac(Fraction(row["eta"]))

        if kind == "QD":
            s_sep = ent_bits(spec_prod_mp(d, mu, eta))
            s_me = ent_bits(spec_qd_me_ceiling_nu0_mp(d, g, mu, eta))
            sg = ent_bits(spec_qd_phig_mp(d, g, mu, eta))
        else:
            s_sep = (2 - mu) * ent_bits(spec_single_mp(d, eta))
            s_me = ent_bits(spec_qcd_me_ceiling_nu0_mp(d, g, mu, eta))
            sg = ent_bits(spec_qcd_phig_mp(d, g, mu, eta))

        gain = min(s_sep, s_me) - sg
        assert gain > 0
        assert abs(s_sep - mp.mpf(row["S_sep_lb_mid"])) < mp.mpf("1e-9")
        assert abs(s_me - mp.mpf(row["S_me_lb_mid"])) < mp.mpf("1e-9")
        assert abs(sg - mp.mpf(row["S_phig_mid"])) < mp.mpf("1e-9")
        assert mp.mpf(row["gain_lo"]) - mp.mpf("1e-9") <= gain <= mp.mpf(row["gain_hi"]) + mp.mpf("1e-9")

        table1_rows.append({
            "kind": kind,
            "d": d,
            "k": k,
            "g": g,
            "mu": row["mu"],
            "nu": row["nu"],
            "eta": row["eta"],
            "S_sep_lb_6": f"{float(s_sep):.6f}",
            "S_me_lb_6": f"{float(s_me):.6f}",
            "S_phig_6": f"{float(sg):.6f}",
            "gain_6": f"{float(gain):.6f}",
        })

    eta08 = mp.mpf("0.8")
    table2_rows = []
    for d in [4, 6, 8, 10, 12, 20, 40]:
        mu_c_qd_kdc = bisect_root(
            lambda m: ent_bits(spec_qd_me_ceiling_nu0_mp(d, 2, m, eta08)) - ent_bits(spec_prod_mp(d, m, eta08)),
            mp.mpf(0), mp.mpf(1)
        )
        mu_c_qd_phi2 = bisect_root(
            lambda m: ent_bits(spec_qd_phig_mp(d, 2, m, eta08)) - ent_bits(spec_prod_mp(d, m, eta08)),
            mp.mpf(0), mp.mpf(1)
        )
        mu_c_qcd_kdc = bisect_root(
            lambda m: ent_bits(spec_qcd_phid_nu0_mp(d, 2, m, eta08)) - ent_bits(spec_prod_mp(d, m, eta08)),
            mp.mpf(0), mp.mpf(1)
        )
        mu_c_qcd_phi2 = bisect_root(
            lambda m: ent_bits(spec_qcd_phig_mp(d, 2, m, eta08)) - ent_bits(spec_prod_mp(d, m, eta08)),
            mp.mpf(0), mp.mpf(1)
        )
        gain_mu1 = ent_bits(spec_prod_mp(d, mp.mpf(1), eta08)) - ent_bits(spec_qcd_phig_mp(d, 2, mp.mpf(1), eta08))
        kdc_qcd_mu1 = ent_bits(spec_prod_mp(d, mp.mpf(1), eta08)) - ent_bits(spec_qcd_phid_nu0_mp(d, 2, mp.mpf(1), eta08))
        assert mu_c_qd_phi2 is not None and mu_c_qd_kdc is not None and mu_c_qd_phi2 < mu_c_qd_kdc
        assert mu_c_qcd_phi2 is not None and mu_c_qcd_kdc is None
        assert gain_mu1 > mp.mpf("0.2")
        assert kdc_qcd_mu1 < 0
        table2_rows.append({
            "d": d,
            "mu_c_qd_kdc_6": f"{float(mu_c_qd_kdc):.6f}",
            "mu_c_qd_phi2_6": f"{float(mu_c_qd_phi2):.6f}",
            "mu_c_qcd_kdc": "none",
            "mu_c_qcd_phi2_6": f"{float(mu_c_qcd_phi2):.6f}",
            "gain_mu1_6": f"{float(gain_mu1):.6f}",
            "kdc_qcd_mu1_6": f"{float(kdc_qcd_mu1):.6f}",
        })

    asym_checks = []
    for g in [2, 3]:
        for eta_str in ["0.4", "0.8"]:
            eta = mp.mpf(eta_str)
            d_big = g * 10000
            gap = ent_bits(spec_prod_mp(d_big, mp.mpf(1), eta)) - ent_bits(spec_qcd_phig_mp(d_big, g, mp.mpf(1), eta))
            lim = (1 - eta) * mp.log(g) / mp.log(2)
            lead = (g - 1) * (1 - eta) * mp.log(d_big) / (d_big * mp.log(2))
            assert abs(gap - lim - lead) < mp.mpf("3e-4")
            asym_checks.append({
                "g": g, "eta": eta_str, "d": d_big,
                "gap": mp.nstr(gap, 12), "limit": mp.nstr(lim, 12),
                "diff": mp.nstr(gap - lim - lead, 6),
            })

    out = {
        "precision_dps": 50,
        "table1_counterexamples": table1_rows,
        "table2_kdc_eta08_crossovers": table2_rows,
        "asymptotic_checks": asym_checks,
    }
    with open(os.path.join(root, "certs", "hp_results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)

    for r in table1_rows:
        print(f"  T1 {r['kind']:3s} d={r['d']:2d} k={r['k']} g={r['g']} mu={r['mu']:5s} eta={r['eta']:3s} | sep_lb={r['S_sep_lb_6']} me_lb={r['S_me_lb_6']} phig={r['S_phig_6']} gain=+{r['gain_6']}")
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
