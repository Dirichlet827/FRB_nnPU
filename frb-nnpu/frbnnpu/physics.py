"""DM inversion, flat-universe distances and the five paper inputs."""
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

# Same numerical constants as the paper analysis. SI except H0 and DM terms.
H0 = 67.4                     # km s^-1 Mpc^-1
OMEGA_M, OMEGA_B, F_IGM = 0.315, 0.0493, 0.83
HALO, HOST = 30.0, 70.0       # pc cm^-3
Z_MIN = 0.002248
C, G, M_P, K_B = 3e8, 6.67e-11, 1.673e-27, 1.380649e-23
PC = 3.086e16                 # metres
MPC = 1e6 * PC
HUBBLE_MPC = C / (1000 * H0)
# H0 to s^-1 and electron column (m^-2) to pc cm^-3.
DM_SCALE = (21 * C * (1000 * H0 / MPC) * OMEGA_B * F_IGM /
            (64 * np.pi * G * M_P) / (PC * 1e6))


def inv_e(z):
    return 1 / np.sqrt(OMEGA_M * (1 + z)**3 + 1 - OMEGA_M)


def excess_dm(z):
    """Expected DM after subtraction of the Milky Way disk (pc cm^-3)."""
    integral = quad(lambda x: (1 + x) * inv_e(x), 0, z)[0]
    return HALO + HOST / (1 + z) + DM_SCALE * integral


DM_MIN = excess_dm(Z_MIN)


def redshift(dm):
    """Invert the mean DM relation and apply the minimum stated in the paper."""
    if not np.isfinite(dm):
        raise ValueError("Nonfinite DM excess")
    if dm <= DM_MIN:
        return Z_MIN
    return brentq(lambda z: excess_dm(z) - dm, Z_MIN, 10.0)


def distances(z):
    """Vector of redshifts -> transverse comoving, luminosity and angular distances in Mpc."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError("Expected a vector of positive finite redshifts")
    d_m = HUBBLE_MPC * np.array([quad(inv_e, 0, zi)[0] for zi in z])
    # Both factors are arrays, so row i depends only on z[i].
    d_l = (1 + z) * d_m
    d_a = d_m / (1 + z)
    return d_m, d_l, d_a


def derive(obs, z):
    """Recompute the paper observables at the supplied row-aligned redshifts."""
    z = np.asarray(z, dtype=float)
    if z.shape != (len(obs),):
        raise ValueError("Require one redshift per row")
    d_m, d_l, d_a = distances(z)
    peak = obs.peak_mhz.to_numpy()
    band = (obs.high_mhz - obs.low_mhz).to_numpy() * (1 + z)
    nu = peak * 1e6
    width = obs.width_s.to_numpy()
    flux = obs.flux_jy.to_numpy() * 1e-26
    fluence = obs.fluence_jy_ms.to_numpy() * 1e-29
    for x in (nu, band, width, flux, fluence):
        if not np.all(np.isfinite(x) & (x > 0)):
            raise ValueError("Invalid frequency, bandwidth, width, flux or fluence")
    energy = 1e7 * 4*np.pi * (d_l*MPC)**2 * fluence * nu / (1 + z)
    luminosity = 1e7 * 4*np.pi * (d_l*MPC)**2 * flux * nu
    tb = flux * (d_a*MPC)**2 * (1 + z)**3 / (2*np.pi * K_B * (nu * width)**2)
    return pd.DataFrame(dict(z=z, d_m_mpc=d_m, d_l_mpc=d_l, d_a_mpc=d_a,
                             band_mhz=band, width_ms=1e3*width/(1+z),
                             log_energy=np.log10(energy), log_luminosity=np.log10(luminosity),
                             log_tb=np.log10(tb), q=peak/band), index=obs.index)
