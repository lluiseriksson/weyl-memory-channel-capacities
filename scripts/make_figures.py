"""Generate publication-grade PDF figures using 50-digit mpmath arithmetic."""

import os
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mp.mp.dps = 50


def ent_bits(items):
    s = mp.mpf(0)
    ln2 = mp.log(2)
    for v, m in items:
        v = mp.mpf(v)
        if v > 0 and m > 0:
            s -= m * v * mp.log(v) / ln2
    return s


def spec_prod(d, mu, eta):
    di = int(d)
    d = mp.mpf(di); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    return [
        ((1 - mu) * (eta + a) ** 2 + mu * (eta + a), 1),
        ((1 - mu) * a * a + mu * a, di - 1),
        ((1 - mu) * a * (eta + a), 2 * di - 2),
        ((1 - mu) * a * a, (di - 1) * (di - 2)),
    ]


def spec_qd_phig(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    u = (1 - mu) * eta * eta + mu * eta
    c = (1 - mu) * eta * a
    b = (1 - mu) * a * a
    w = mu * (1 - eta) * g / d
    return [
        (u + w + (2 / g) * c + b, 1),
        ((2 / g) * c + b, gi * gi - 1),
        ((1 / g) * c + b, 2 * gi * (di - gi)),
        (w + b, ri - 1),
        (b, (di - gi) ** 2 - (ri - 1)),
    ]


def spec_qcd_phig(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    c = (1 - mu) * eta * a
    b = (1 - mu) * a * a
    w = mu * (1 - eta) * g / d
    e_term = (1 - mu) * eta * eta / g
    return [
        (e_term + (2 / g) * c + b + mu * eta + w, 1),
        (e_term + (2 / g) * c + b, gi - 1),
        ((2 / g) * c + b, gi * (gi - 1)),
        ((1 / g) * c + b, 2 * gi * (di - gi)),
        (w + b, ri - 1),
        (b, (di - gi) ** 2 - (ri - 1)),
    ]


def spec_qd_phid_nu0(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    u = (1 - mu) * eta * eta + mu * eta
    c = (1 - mu) * eta * a
    b = (1 - mu) * a * a
    w = mu * (1 - eta) * g / d
    return [
        (u + w + (2 / d) * c + b, 1),
        (w + (2 / d) * c + b, ri - 1),
        ((2 / d) * c + b, di * di - ri),
    ]


def spec_qcd_phid_nu0(d, g, mu, eta):
    di, gi = int(d), int(g); ri = di // gi
    d = mp.mpf(di); g = mp.mpf(gi); mu = mp.mpf(mu); eta = mp.mpf(eta)
    a = (1 - eta) / d
    c = (1 - mu) * eta * a
    b = (1 - mu) * a * a
    e_term = (1 - mu) * eta * eta / d
    return [
        (e_term + (2 / d) * c + b + mu * g / d, ri),
        (e_term + (2 / d) * c + b, di - ri),
        ((2 / d) * c + b, di * di - di),
    ]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(root, "paper")
    os.makedirs(paper_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "pdf.fonttype": 42,
    })

    # Figure 1: d = 4, eta = 0.8, nu = 0 mutual information I(E_2) = 4 - S(E_2) vs mu
    mus = [mp.mpf(i) / 100 for i in range(101)]
    mus_f = [float(m) for m in mus]
    eta = mp.mpf("0.8")
    log2_d2 = mp.mpf(4)  # log2(4^2) = 4 bits

    I_prod_qcd = [float(log2_d2 - ent_bits(spec_prod(4, m, eta))) for m in mus]
    I_phi2_qcd = [float(log2_d2 - ent_bits(spec_qcd_phig(4, 2, m, eta))) for m in mus]
    I_phi4_qcd = [float(log2_d2 - ent_bits(spec_qcd_phid_nu0(4, 2, m, eta))) for m in mus]

    I_prod_qd = [float(log2_d2 - ent_bits(spec_prod(4, m, eta))) for m in mus]
    I_phi2_qd = [float(log2_d2 - ent_bits(spec_qd_phig(4, 2, m, eta))) for m in mus]
    I_phi4_qd = [float(log2_d2 - ent_bits(spec_qd_phid_nu0(4, 2, m, eta))) for m in mus]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax1.plot(mus_f, I_phi2_qcd, color="#0b5394", label=r"Subgroup Bell $|\Phi_2\rangle$ (rank 2)")
    ax1.plot(mus_f, I_prod_qcd, color="#444444", linestyle="--", label=r"Product $|0,0\rangle$ (rank 1)")
    ax1.plot(mus_f, I_phi4_qcd, color="#b43c2c", linestyle=":", label=r"Maximally entangled $|\Phi_4\rangle$ (rank 4)")
    ax1.axvline(0.840966, color="#0b5394", linestyle="-.", linewidth=1.0, alpha=0.65)
    ax1.annotate(r"$\mu_c^{\Phi_2} \approx 0.841$", xy=(0.841, 2.55), xytext=(0.48, 2.38),
                 arrowprops=dict(arrowstyle="->", color="#0b5394", lw=1.0), fontsize=8.8, color="#0b5394")
    ax1.set_title(r"(a) QCD channel ($d=4, \eta=0.8, \nu=0$)")
    ax1.set_xlabel(r"Memory parameter $\mu$")
    ax1.set_ylabel(r"Mutual information $I(\mathcal{E}_2)$ [bits]")
    ax1.set_xlim(0.0, 1.0)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(mus_f, I_phi2_qd, color="#0b5394", label=r"Subgroup Bell $|\Phi_2\rangle$ (rank 2)")
    ax2.plot(mus_f, I_prod_qd, color="#444444", linestyle="--", label=r"Product $|0,0\rangle$ (rank 1)")
    ax2.plot(mus_f, I_phi4_qd, color="#b43c2c", linestyle=":", label=r"Maximally entangled $|\Phi_4\rangle$ (rank 4)")
    ax2.axvline(0.489614, color="#0b5394", linestyle="-.", linewidth=1.0, alpha=0.65)
    ax2.axvline(0.588814, color="#b43c2c", linestyle="-.", linewidth=1.0, alpha=0.65)
    ax2.annotate(r"$\mu_c^{\Phi_2} \approx 0.490$", xy=(0.490, 2.55), xytext=(0.12, 2.75),
                 arrowprops=dict(arrowstyle="->", color="#0b5394", lw=1.0), fontsize=8.8, color="#0b5394")
    ax2.annotate(r"$\mu_c^{\mathrm{KDC}} \approx 0.589$", xy=(0.589, 2.63), xytext=(0.64, 2.35),
                 arrowprops=dict(arrowstyle="->", color="#b43c2c", lw=1.0), fontsize=8.8, color="#b43c2c")
    ax2.set_title(r"(b) QD channel ($d=4, \eta=0.8, \nu=0$)")
    ax2.set_xlabel(r"Memory parameter $\mu$")
    ax2.set_ylabel(r"Mutual information $I(\mathcal{E}_2)$ [bits]")
    ax2.set_xlim(0.0, 1.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig1_path = os.path.join(paper_dir, "fig_phase_diagram.pdf")
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: (a) Persistent asymptotic advantage at mu=1, eta=0.8, nu=0 for even d=4..40
    #           (b) Sharp phase diagram in (eta, nu) for mu=1 QCD (Theorem 4(b))
    ds = list(range(4, 42, 2))
    gain_phi2 = [float(ent_bits(spec_prod(d, 1, eta)) - ent_bits(spec_qcd_phig(d, 2, 1, eta))) for d in ds]
    gain_phid = [float(ent_bits(spec_prod(d, 1, eta)) - ent_bits(spec_qcd_phid_nu0(d, 2, 1, eta))) for d in ds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    ax1.plot(ds, gain_phi2, marker="o", markersize=4.5, color="#0b5394", label=r"$I(|\Phi_2\rangle) - I(|0,0\rangle)$ (rank 2)")
    ax1.plot(ds, gain_phid, marker="s", markersize=4.0, color="#b43c2c", linestyle="--", label=r"$I(|\Phi_d\rangle) - I(|0,0\rangle)$ (KDC rank $d$)")
    ax1.axhline(0.2, color="#0b5394", linestyle=":", linewidth=1.2, label=r"Asymptotic limit $1-\eta = 0.20$ bits")
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.set_title(r"(a) Full-correlation QCD advantage ($\mu=1, \nu=0, \eta=0.8$)")
    ax1.set_xlabel(r"Even local dimension $d$")
    ax1.set_ylabel(r"Capacity advantage over $|0,0\rangle$ [bits]")
    ax1.set_xlim(3, 41)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="center right", frameon=True)

    # Panel (b): (eta, nu) phase diagram for d=4 QCD at mu=1: eta in [-1/3, 1], nu in [0, 1]
    etas_pos = np.linspace(0.0, 1.0, 200)
    etas_neg = np.linspace(-1.0 / 3.0, 0.0, 100)
    ax2.fill_between(etas_pos, 0.0, etas_pos, color="#cfe2f3", alpha=0.85, label=r"$|\Phi_2\rangle$ optimal ($\nu < |\eta|$)")
    ax2.fill_between(etas_neg, 0.0, -etas_neg, color="#cfe2f3", alpha=0.85)
    ax2.fill_between(etas_pos, etas_pos, 1.0, color="#f4cccc", alpha=0.85, label=r"$|\Phi_d\rangle$ optimal ($\nu > |\eta|$)")
    ax2.fill_between(etas_neg, -etas_neg, 1.0, color="#f4cccc", alpha=0.85)
    ax2.plot(etas_pos, etas_pos, color="#111111", linewidth=2.0, label=r"Sharp phase boundary $\nu = |\eta|$")
    ax2.plot(etas_neg, -etas_neg, color="#111111", linewidth=2.0)
    ax2.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.text(0.52, 0.20, r"Subgroup Bell $|\Phi_2\rangle$" + "\n(Schmidt rank 2)", fontsize=9.2, color="#0b5394", ha="center")
    ax2.text(0.22, 0.72, r"Maximally entangled $|\Phi_d\rangle$" + "\n(Schmidt rank $d$)", fontsize=9.2, color="#990000", ha="center")
    ax2.set_title(r"(b) Exact $\mu=1$ QCD phase diagram ($d=4$ domain)")
    ax2.set_xlabel(r"Channel parameter $\eta \in [-1/(d-1), 1]$")
    ax2.set_ylabel(r"Phase anticorrelation parameter $\nu \in [0, 1]$")
    ax2.set_xlim(-1.0 / 3.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, fontsize=8.3)

    plt.tight_layout()
    fig2_path = os.path.join(paper_dir, "fig_asymptotic_and_boundary.pdf")
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {fig1_path} and {fig2_path}")


if __name__ == "__main__":
    main()
