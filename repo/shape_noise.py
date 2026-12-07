#!/usr/bin/env python
### ChatGPT
import numpy as np
from scipy.integrate import quad


def shape_noise(N_lens, n_src, sigma_gamma, rp_edges,
                Omega_m, h, zlens, zsource, comoving=True):
    """
    Shape noise on stacked DeltaSigma for flat LambdaCDM.

    Inputs
    ------
    N_lens      : Number of lenses.
    n_src       : Background-source density [arcmin^-2].
    sigma_gamma : RMS shape noise per shear component.
    rp_edges    : Projected radial-bin edges [comoving Mpc/h].
    Omega_m     : Present-day total matter density fraction.
    h           : H0 / (100 km/s/Mpc).
    zlens       : Representative lens redshift.
    zsource     : Representative source redshift.
    comoving    : True for comoving surface densities; False for physical.

    Outputs
    -------
    Sigma_crit       : Critical surface density [Msun/Mpc^2].
    sigma_DeltaSigma : 1-sigma errors per bin [Msun/Mpc^2].
    cov_DeltaSigma   : Diagonal covariance [(Msun/Mpc^2)^2].
    """
    rp_edges = np.asarray(rp_edges, dtype=float)

    if not (0 < zlens < zsource):
        raise ValueError("Require 0 < zlens < zsource.")
    if N_lens <= 0 or n_src <= 0 or h <= 0:
        raise ValueError("N_lens, n_src, and h must be positive.")
    if Omega_m < 0 or sigma_gamma < 0:
        raise ValueError("Omega_m and sigma_gamma must be nonnegative.")
    if (rp_edges.ndim != 1 or rp_edges.size < 2
            or np.any(rp_edges < 0)
            or np.any(np.diff(rp_edges) <= 0)):
        raise ValueError("rp_edges must be nonnegative and increasing.")

    # 1. Constants and expansion history; radiation neglected.
    c = 299792.458              # km/s
    G = 4.30091727003628e-9     # Mpc (km/s)^2 / Msun
    H0 = 100.0 * h             # km/s/Mpc

    def inv_E(z):
        return 1.0 / np.sqrt(Omega_m * (1.0 + z)**3 + 1.0 - Omega_m)

    # 2. Comoving distances [Mpc].
    chi_l = (c / H0) * quad(inv_E, 0.0, zlens)[0]
    chi_s = (c / H0) * quad(inv_E, 0.0, zsource)[0]

    # 3. Physical critical surface density [Msun/Mpc^2].
    Sigma_crit = (
        c**2 / (4.0 * np.pi * G)
        * (1.0 + zlens) * chi_s / (chi_l * (chi_s - chi_l))
    )

    if comoving:
        Sigma_crit /= (1.0 + zlens)**2

    # 4. Convert comoving Mpc/h -> comoving Mpc -> radians -> arcmin.
    theta_edges_arcmin = (
        (rp_edges / h) / chi_l * (180.0 * 60.0 / np.pi)
    )

    # 5. Angular annulus areas and expected lens-source pair counts.
    area = np.pi * np.diff(theta_edges_arcmin**2)  # arcmin^2
    N_pairs = N_lens * n_src * area

    # 6. Shape-noise variance and diagonal covariance.
    variance = (Sigma_crit * sigma_gamma)**2 / N_pairs

    return {
        "Sigma_crit": Sigma_crit,
        "sigma_DeltaSigma": np.sqrt(variance),
        "cov_DeltaSigma": np.diag(variance),
        "var_DeltaSigma": variance,
    }



if __name__ == "__main__":
    result = shape_noise(
        N_lens=1000,
        n_src=10.0,                             # arcmin^-2
        sigma_gamma=0.26,                       # per-component RMS
        rp_edges=np.geomspace(0.1, 10.0, 16),  # comoving Mpc/h
        Omega_m=0.3,
        h=0.7,
        zlens=0.3,
        zsource=1.0,
        comoving=True,
    )

    sigma_DS = result["sigma_DeltaSigma"]
    cov_DS = result["cov_DeltaSigma"]