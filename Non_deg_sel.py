import numpy as np
import mpmath as mp
from mpmath import sqrt, pi, exp, erf, erfi, quad, im, fac, gamma, fabs, laguerre
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['text.usetex'] = True
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
from typing import Sequence
import time
from multiprocessing import Pool  # Important for pre-computation
import scipy.constants as const
import warnings

mp.dps = 50  # Reduce precision for speed, adjust if needed
mp.pretty = True

# ==========================================================================
# ===== SCRIPT 1: PHYSICS ENGINE (Potential and Dipole Definitions) ========
# ==========================================================================

# --- Potential Constants ---
emass = 0.5110e6
mu = 1728.4 * emass
a0 = 2.68e-4
epsilong = 0
epsilone = 4.05231193892544
dg = 4.412969573651201
de = 2.3367301872448003
ag = 0.8048877929890457
ae = 0.6886877635309723
x0g = 1.8324
x0e = 1.9126
CONV_eV_inv_to_A = 1970.0

# --- Potential Functions ---
def epsilonl(l):
    if l == 0: return epsilong
    if l == 2: return epsilone
    else: return 0
def potdepth(l):
    if l == 0: return dg
    if l == 2: return de
    else: return 0
def al(l):
    if l == 0: return ag * a0
    if l == 2: return ae * a0
    else: return 0
def omegal(l):
    # We use np.sqrt for arrays
    return np.sqrt((2*potdepth(l))/((al(l)**2) * mu))
def chil(l):
    # We use np.sqrt for arrays
    return 1/np.sqrt(8 * (al(l)**2) * potdepth(l) * mu)
def omegalnu(l, nu):
    # Returns absolute energy in eV
    # Ensure nu is float for operations
    nu = float(nu)
    return epsilonl(l) + (omegal(l) * (nu + 0.5)) - (omegal(l) * chil(l) * (nu + 0.5)**2)
def x0l(l):
    if l == 0: return x0g * a0
    if l == 2: return x0e * a0
    else: return 0
def jl(l):
    # We use mp.sqrt here for precision
    return (2* al(l) * mp.sqrt(2*mu*potdepth(l))) - 1
def yl(x, l):
    return (jl(l) + 1) * mp.exp(-(x - x0l(l))/al(l))
def nor(l, nu):
    # We use mpmath here for precision
    try:
        # Ensure nu is integer for fac
        nu_int = int(nu)
        if nu_int != nu: nu_int=0  # Avoid error if nu is not exactly integer
        # We use mp.fabs and mp.gamma
        val = mp.sqrt((mp.fac(nu_int) * mp.fabs(jl(l) - 2*nu)) / (al(l) * mp.gamma(jl(l) - nu + 1)))
    except (ValueError, TypeError, OverflowError):
        val = 0  # Handle error if gamma or fac are not defined or overflow
    return val
def xi(x, l, nu):
    # We use mpmath here
    norm_val = nor(l, nu)
    if norm_val == 0: return mp.mpf(0)  # If normalization is zero, the wavefunction is zero
    jl_val = jl(l)
    al_val = al(l)
    x0l_val = x0l(l)
    yl_val = yl(x, l)
    # We use mp.exp and mp.power
    term1 = mp.exp(-yl_val/2)
    term2 = mp.power(jl_val + 1, (0.5*jl_val - nu))
    term3 = mp.exp(-jl_val*(x - x0l_val)/(2*al_val))
    term4 = mp.exp(nu*(x - x0l_val)/al_val)
    # We use mp.laguerre
    try:
        lag_val = mp.laguerre(int(nu), mp.fabs(jl_val - 2*nu), yl_val)
    except (ValueError, TypeError):
        lag_val = 0  # Handle error if laguerre fails
    return norm_val * term1 * term2 * term3 * term4 * lag_val

# --- Dipole Functions ---
def mu_V_of_x(x, x0, mu0=0.0, mu1=1.0/a0, mu2=0.0):
    dx = x - x0
    # We use mpmath for consistency
    return mp.mpf(mu0) + mp.mpf(mu1)*dx + mp.mpf(0.5)*mp.mpf(mu2)*dx*dx

def dip_Vib(nu, nu1, l):
    x0 = x0l(l)
    # Convert nu, nu1 to mpf for xi
    nu_mp, nu1_mp = mp.mpf(nu), mp.mpf(nu1)
    def integrand(x):
        # Ensure xi receives mpf
        return xi(mp.mpf(x), l, nu_mp) * mu_V_of_x(mp.mpf(x), x0, mu1=mp.mpf(1.0)/a0) * xi(mp.mpf(x), l, nu1_mp)
    try:
        # We use mpmath.quad
        val = mp.quad(integrand, [0.0, 15*x0g*a0])  # Larger integration range
    except Exception as e:
        # print(f"Warning: Integration failed for dip_Vib({nu}, {nu1}, l={l}): {e}")
        val = 0
    # Return standard float for numpy
    return float(val)

def mu_AX_of_x(x):
    r_A = x * CONV_eV_inv_to_A
    a0, a1, a2, a3 = 0.260232, 0.220028, -0.562745, 0.194236
    # We use mpmath for consistency
    r_A_mp = mp.mpf(r_A)
    return mp.mpf(a0) + mp.mpf(a1)*r_A_mp + mp.mpf(a2)*(r_A_mp**2) + mp.mpf(a3)*(r_A_mp**3)

def dip_A_to_X(nu_A, nu_X):
    # Convert to mpf
    nu_A_mp, nu_X_mp = mp.mpf(nu_A), mp.mpf(nu_X)
    def integrand(x):
        # Ensure xi receives mpf
        return xi(mp.mpf(x), 2, nu_A_mp) * mu_AX_of_x(mp.mpf(x)) * xi(mp.mpf(x), 0, nu_X_mp)
    try:
        # We use mpmath.quad
        val = mp.quad(integrand, [0.0, 15*x0g*a0])
    except Exception as e:
        # print(f"Warning: Integration failed for dip_A_to_X({nu_A}, {nu_X}): {e}")
        val = 0
    # Return standard float for numpy
    return float(val)


# =========================================================================
# ===== SCRIPT 2: THEORY ENGINE (MODIFIED) ================================
# =========================================================================

# --- Physical Constants and Conversions ---
cl = 299792458
hbar = 1.054571817e-34
eps0 = 8.8541878188e-12
eV_to_J = 1.602176634e-19
eV_to_rad_s = eV_to_J / hbar

def omega_from_eV(E_eV):
    # Convert to mpf before multiplying
    return mp.mpf(E_eV) * eV_to_rad_s

# --- Auxiliary Functions ---
def Theta(x):
    return mp.mpf(1.0) if x >= 0 else mp.mpf(0.0)

def omega_k(k, E0_1_eV, E0_2_eV):
    if k == 1: return omega_from_eV(E0_1_eV)
    elif k == 2: return omega_from_eV(E0_2_eV)
    else: raise ValueError(f"k must be 1 or 2, got {k}")

# --- Modified Detuning Functions ---
# They accept frequencies (rad/s) and decay rates (1/s) directly
def Delta_k_fj_mod(k, omega_f, omega_j, E0_1_eV, E0_2_eV):
    return omega_f - omega_j - omega_k(k, E0_1_eV, E0_2_eV)
def Delta_k_j_mod(k, omega_j, E0_1_eV, E0_2_eV):
    return omega_j - omega_k(k, E0_1_eV, E0_2_eV)
def Delta_gamma_fj_mod(gamma_f, kappa_j):
    return gamma_f - kappa_j
def delta_omega_fj_12_mod(omega_f, omega_j, E0_1_eV, E0_2_eV):
    w1 = omega_k(1, E0_1_eV, E0_2_eV)
    w2 = omega_k(2, E0_1_eV, E0_2_eV)
    return omega_f - (2 * omega_j) - (w1 - w2)
def delta_gamma_fj_mod(gamma_f, kappa_j):
    return -((gamma_f / 2) - kappa_j)

# --- Modified Amplitude Functions (F, Psi, G, phase) ---
# They must accept omega_f, gamma_f, omega_j, kappa_j instead of alpha, nu

def F1_2p_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, t_LNp, tau):
    w1 = omega_k(1, E0_1_eV, E0_2_eV); w2 = omega_k(2, E0_1_eV, E0_2_eV)
    # Convert times to mpf and to seconds
    t, t0, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t, t0, Tp, Te, t_LNp, tau])
    Z_common = mp.mpc(0, 1) * Tp * (w1 + w2 - omega_f + mp.mpc(0, 1) * gamma_f / 2)
    z1 = (-2*t0 + Te + 2*tau + t_LNp) / (4*Tp) + Z_common
    z2 = ( 2*t0 - tau + t_LNp) / (4*Tp) - Z_common
    z3 = ( 2*t  + tau - t_LNp) / (4*Tp) + Z_common
    z4 = (-2*t  + Te + t_LNp) / (4*Tp) - Z_common
    return -mp.erf(z1) - mp.erf(z2) + mp.erf(z3) + mp.erf(z4)

def F2_2p_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, t_LNp, tau):
    w1 = omega_k(1, E0_1_eV, E0_2_eV); w2 = omega_k(2, E0_1_eV, E0_2_eV)
    t, t0, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t, t0, Tp, Te, t_LNp, tau])
    Z_common = mp.mpc(0, 1) * Tp * (w1 + w2 - omega_f + mp.mpc(0, 1) * gamma_f / 2)
    z1 = ( 2*t0 - Te - 2*tau + t_LNp) / (4*Tp) - Z_common
    z2 = (-2*t  + Te - t_LNp) / (4*Tp) - Z_common
    return -mp.erf(z1) + mp.erf(z2)

def phi_osc_mod(Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, tau):
    Te_s, tau_sec = mp.mpf(Te) * 1e-15, mp.mpf(tau) * 1e-15
    delta_w = delta_omega_fj_12_mod(omega_f, omega_j, E0_1_eV, E0_2_eV)
    delta_g = delta_gamma_fj_mod(gamma_f, kappa_j)
    exponent = (mp.mpc(0, 0.5)) * (Te_s + tau_sec) * delta_w - (mp.mpf(0.5)) * (Te_s + tau_sec) * delta_g
    return mp.mpf(1) - mp.exp(exponent)

def Psi_2p_gf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau):
    w1 = omega_k(1, E0_1_eV, E0_2_eV); w2 = omega_k(2, E0_1_eV, E0_2_eV)
    t_LNp_s, tau_sec = mp.mpf(t_LNp) * 1e-15, mp.mpf(tau) * 1e-15
    # Call the modified versions of F1, F2, phi
    f1 = F1_2p_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, t_LNp, tau)
    f2 = F2_2p_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, t_LNp, tau)
    phi = phi_osc_mod(Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, tau)
    phase_pref = mp.exp(mp.mpc(0, -0.5) * (t_LNp_s - tau_sec) * (w1 + w2 - omega_f + mp.mpc(0, 1) * gamma_f / 2))
    return phase_pref * (f1 + f2 * phi)

def F1_1p_mf_mod(t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau):
    t0, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t0, Tp, Te, t_LNp, tau])
    Delta_fj_1 = Delta_k_fj_mod(1, omega_f, omega_j, E0_1_eV, E0_2_eV)
    Delta_g_fj = Delta_gamma_fj_mod(gamma_f, kappa_j)
    Z_common = mp.mpc(0, -2) * Tp * (Delta_fj_1 - mp.mpc(0, 1) * Delta_g_fj / 2)
    z1 = (-2*t0 + Te + 2*tau - t_LNp) / (4*Tp) + Z_common
    z2 = (-2*t0 + tau - t_LNp) / (4*Tp) + Z_common
    return mp.erf(z1) - mp.erf(z2)

def F2_1p_mf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau):
    t, t0, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t, t0, Tp, Te, t_LNp, tau])
    Delta_fj_1 = Delta_k_fj_mod(1, omega_f, omega_j, E0_1_eV, E0_2_eV)
    Delta_g_fj = Delta_gamma_fj_mod(gamma_f, kappa_j)
    Z_common = mp.mpc(0, -2) * Tp * (Delta_fj_1 - mp.mpc(0, 1) * Delta_g_fj / 2)
    z1 = ( t - t0 + tau - t_LNp) / (4*Tp) + Z_common
    z2 = (-2*t0 + Te + 2*tau - t_LNp) / (4*Tp) + Z_common
    return mp.erf(z1) - mp.erf(z2)

def Psi_1p_mf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau):
    t_s, t0_s, Te_s, t_LNp_s, tau_sec = (mp.mpf(x) * 1e-15 for x in [t, t0, Te, t_LNp, tau])
    # Call the modified versions of F1, F2
    f1 = F1_1p_mf_mod(t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau)
    f2 = F2_1p_mf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau)
    Delta_fj_1 = Delta_k_fj_mod(1, omega_f, omega_j, E0_1_eV, E0_2_eV)
    Delta_g_fj = Delta_gamma_fj_mod(gamma_f, kappa_j)
    phase_pref = mp.exp(mp.mpc(0, 1) * (t_LNp_s - tau_sec) * (Delta_fj_1 - mp.mpc(0, 1) * Delta_g_fj / 2))
    return phase_pref * (f1 + f2 * Theta(-t_s - t0_s + Te_s + tau_sec))

def F1_1p_gm_mod(t, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau):
    t, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t, Tp, Te, t_LNp, tau])
    Delta_j_2 = Delta_k_j_mod(2, omega_j, E0_1_eV, E0_2_eV)
    gamma_j = kappa_j
    Z_common = mp.mpc(0, -2) * Tp * (Delta_j_2 - mp.mpc(0, 1) * gamma_j / 2)
    Z_common_conj = mp.mpc(0, 2) * Tp * (Delta_j_2 + mp.mpc(0, 1) * gamma_j / 2)  # Corrected: sign of gamma also changes
    z1 = ( 2*t + tau - t_LNp) / (4*Tp) + Z_common
    z2 = (-2*t + Te + t_LNp) / (4*Tp) + Z_common_conj
    return -mp.erf(z1) - mp.erf(z2)

def F2_1p_gm_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau):
    t, t0, Tp, Te, t_LNp, tau = (mp.mpf(x) * 1e-15 for x in [t, t0, Tp, Te, t_LNp, tau])
    Delta_j_2 = Delta_k_j_mod(2, omega_j, E0_1_eV, E0_2_eV)
    gamma_j = kappa_j
    Z_common_conj = mp.mpc(0, 2) * Tp * (Delta_j_2 + mp.mpc(0, 1) * gamma_j / 2)  # Corrected
    z1 = (-2*t + Te + t_LNp) / (4*Tp) + Z_common_conj
    z2 = (-t + t0 - tau + t_LNp) / (4*Tp) + Z_common_conj
    return mp.erf(z1) - mp.erf(z2)

def Psi_1p_gm_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau):
    t_s, t0_s, Te_s, t_LNp_s, tau_sec = (mp.mpf(x) * 1e-15 for x in [t, t0, Te, t_LNp, tau])
    # Call the modified versions of F1, F2
    f1 = F1_1p_gm_mod(t, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau)
    f2 = F2_1p_gm_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau)
    Delta_j_2 = Delta_k_j_mod(2, omega_j, E0_1_eV, E0_2_eV)
    gamma_j = kappa_j
    phase_pref = mp.exp(mp.mpc(0, 1) * (t_LNp_s - tau_sec) * (Delta_j_2 - mp.mpc(0, 1) * gamma_j / 2))
    return phase_pref * (f1 + f2 * Theta(-t_s - t0_s + Te_s + tau_sec))

def G_2ph_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_f, gamma_f):
    w1 = omega_k(1, E0_1_eV, E0_2_eV); w2 = omega_k(2, E0_1_eV, E0_2_eV)
    Tp_s = mp.mpf(Tp) * 1e-15
    return mp.exp(-(Tp_s**2) * (w1 + w2 - omega_f + mp.mpc(0, 1) * gamma_f / 2)**2)

def G_mf_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j):
    Tp_s = mp.mpf(Tp) * 1e-15
    Delta_fj_1 = Delta_k_fj_mod(1, omega_f, omega_j, E0_1_eV, E0_2_eV)
    Delta_g_fj = Delta_gamma_fj_mod(gamma_f, kappa_j)
    return mp.exp(-4 * (Tp_s**2) * (Delta_fj_1 - mp.mpc(0, 1) * Delta_g_fj / 2)**2)

def G_gm_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_j, kappa_j):
    Tp_s = mp.mpf(Tp) * 1e-15
    Delta_j_2 = Delta_k_j_mod(2, omega_j, E0_1_eV, E0_2_eV)
    gamma_j = kappa_j
    return mp.exp(-4 * (Tp_s**2) * (Delta_j_2 - mp.mpc(0, 1) * gamma_j / 2)**2)

def phase_mf_nd_mod(t0, omega_f, gamma_f, omega_j, kappa_j, E0_1_eV, E0_2_eV):
    t0_s = mp.mpf(t0) * 1e-15
    delta_w = delta_omega_fj_12_mod(omega_f, omega_j, E0_1_eV, E0_2_eV)
    delta_g = delta_gamma_fj_mod(gamma_f, kappa_j)
    return mp.exp(t0_s * (mp.mpc(0, 1) * delta_w - delta_g))

def phase_gm_nd_mod(t, omega_f, gamma_f, omega_j, kappa_j, E0_1_eV, E0_2_eV):
    t_s = mp.mpf(t) * 1e-15
    delta_w = delta_omega_fj_12_mod(omega_f, omega_j, E0_1_eV, E0_2_eV)
    delta_g = delta_gamma_fj_mod(gamma_f, kappa_j)
    return mp.exp(t_s * (mp.mpc(0, 1) * delta_w - delta_g))


# --- Key Modified Function ---
def lambdasum_term_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                              omega_f, gamma_f,  # Final state f info
                              omega_j, kappa_j, Dj_SI,  # Intermediate state j info
                              t_LNp, tau):
    """Computes the contribution for ONE intermediate state j."""

    matmul = Dj_SI  # Use the pre-computed value

    # Recompute detunings using the frequencies/decays passed as arguments
    delta_w = delta_omega_fj_12_mod(omega_f, omega_j, E0_1_eV, E0_2_eV)
    delta_g = delta_gamma_fj_mod(gamma_f, kappa_j)
    denm = delta_w + mp.mpc(0, 1) * delta_g

    if denm == 0: return mp.mpc(0)
    pref = matmul / denm

    # Call the modified versions of G, Psi, phase, etc.
    G1 = G_2ph_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_f, gamma_f)
    Psi1 = Psi_2p_gf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau)
    term1 = G1 * Psi1

    P2 = phase_mf_nd_mod(t0, omega_f, gamma_f, omega_j, kappa_j, E0_1_eV, E0_2_eV)
    G2 = G_mf_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j)
    Psi2 = Psi_1p_mf_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_f, gamma_f, omega_j, kappa_j, t_LNp, tau)
    term2 = P2 * G2 * Psi2

    P3 = phase_gm_nd_mod(t, omega_f, gamma_f, omega_j, kappa_j, E0_1_eV, E0_2_eV)
    G3 = G_gm_nd_mod(Tp, E0_1_eV, E0_2_eV, omega_j, kappa_j)
    Psi3 = Psi_1p_gm_mod(t, t0, Tp, Te, E0_1_eV, E0_2_eV, omega_j, kappa_j, t_LNp, tau)
    term3 = P3 * G3 *
