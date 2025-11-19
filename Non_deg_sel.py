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
    term3 = P3 * G3 * Psi3

    return pref * (term1 + term2 + term3)


# --- Modified Sum Function ---
def Lambda_e_alpha_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                              final_state_params,   # Dictionary {'omega_f': ..., 'gamma_f': ...}
                              intermediate_states_list,  # List of dicts from __main__
                              t_LNp, tau):
    """Sum over the master list of intermediate states."""

    s_12 = mp.mpc(0)
    s_21 = mp.mpc(0)

    omega_f = final_state_params['omega_f']
    gamma_f = final_state_params['gamma_f']

    for state_j in intermediate_states_list:
        # Extract pre-computed data for state j
        omega_j = state_j['Ej_rad_s']
        kappa_j = state_j['kappa_j']
        Dj_SI   = state_j['Dj_SI']

        # Avoid self-transition j->j (if omega_j equals omega_f)
        # Compare with a small tolerance due to finite precision
        if mp.fabs(omega_j - omega_f) < 1e-10 * omega_f:
             continue

        # Normal
        s_12 += lambdasum_term_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                                          omega_f, gamma_f,
                                          omega_j, kappa_j, Dj_SI,
                                          t_LNp, tau)
        # Exchanged
        s_21 += lambdasum_term_modificado(t, t0, Tp, Te, E0_2_eV, E0_1_eV,  # E1 <-> E2
                                          omega_f, gamma_f,
                                          omega_j, kappa_j, Dj_SI,
                                          t_LNp, tau)

    return s_12 + s_21


# --- Amplitude and Probability (Slightly Modified) ---
def A_alpha_nd_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                          final_state_params, intermediate_states_list,
                          t_LNp, tau, A_q):
    w1 = omega_k(1, E0_1_eV, E0_2_eV); w2 = omega_k(2, E0_1_eV, E0_2_eV)
    n = mp.mpf(1)  # Refractive index
    pref_num = -(mp.power(2 * mp.pi, 1.25)) * mp.mpc(0, 1) * mp.sqrt(w1 * w2)
    pref_den = 8 * mp.pi * mp.mpf(hbar) * mp.mpf(eps0) * n * mp.mpf(cl) * mp.mpf(A_q)

    # Convert Tp, Te to mpf and to seconds
    Tp_s = mp.mpf(Tp) * 1e-15
    Te_s = mp.mpf(Te) * 1e-15

    if Te_s == 0: return mp.mpc(0)
    # We use mp.sqrt
    pref_gate = mp.sqrt(Tp_s / Te_s)

    prefactor = (pref_num / pref_den) * pref_gate

    # Call the modified version of Lambda
    Lambda = Lambda_e_alpha_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                                       final_state_params, intermediate_states_list,
                                       t_LNp, tau)
    return prefactor * Lambda

def p_alpha_nd_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                          final_state_params, intermediate_states_list,
                          t_LNp, tau, A_q):
    # Call the modified version of A_alpha
    a1 = A_alpha_nd_modificado(t, t0, Tp, Te, E0_1_eV, E0_2_eV,
                               final_state_params, intermediate_states_list,
                               t_LNp, tau, A_q)
    # mp.conj for complex conjugate
    result = a1 * mp.conj(a1)
    # Return standard float for plotting
    return float(result.real)  # Probability must be real


# =========================================================================
# ================== INTEGRATION AND EXECUTION BRIDGE =====================
# =========================================================================
if __name__ == "__main__":

    print("Starting integration...")
    start_time = time.time()

    # --- 1. Define Model Structure ---
    N_levels_X = 13  # Intermediate states in X band (v=0..12)
    N_levels_A = 13  # Intermediate/final states in A band (v=0..12)
    N = N_levels_X   # Used by some Script 1 functions

    v_i = 0  # Initial state is |X, v=0>
    v_f = 5  # Target final state is |A, v=0>

    # --- 2. Pre-compute Physical Data (using Script 1) ---
    print("Precomputing OH energies...")
    energies_X_eV = np.array([omegalnu(0, i) for i in range(N_levels_X)])
    energies_A_eV = np.array([omegalnu(2, i) for i in range(N_levels_A)])

    # --- 3. Build Detailed Master List ---
    intermediate_states_list = []
    print(f"Building {N_levels_X + N_levels_A} intermediate states...")

    # LOOP 1: Add all X states (Path X->X->A)
    print("Computing dipoles: Path 1 (X->X->A)...")
    dip_jobs_r1 = [(v_f, v_j_X, v_j_X, v_i, 0) for v_j_X in range(N_levels_X)]
    def calculate_dip_r1(args):
        vf, vjx, vjx2, vi, l0 = args
        d_fj = dip_A_to_X(vf, vjx)
        d_ji = dip_Vib(vjx2, vi, l0)
        return d_fj * d_ji
    with Pool(10) as p:
        Dj_rel_r1 = p.map(calculate_dip_r1, dip_jobs_r1)

    for v_j_X in range(N_levels_X):
        Ej_eV = energies_X_eV[v_j_X]
        kappa_j = 1.0 / 1e-12  # Fast decay for X
        intermediate_states_list.append({
            "energia_eV": Ej_eV,
            "Dj_rel": Dj_rel_r1[v_j_X],
            "kappa_j": kappa_j,
            "path": f"X({v_j_X})"
        })

    # LOOP 2: Add all A states (Path X->A->A)
    print("Computing dipoles: Path 2 (X->A->A)...")
    dip_jobs_r2 = [(v_f, v_j_A, 2, v_j_A, v_i) for v_j_A in range(N_levels_A)]
    def calculate_dip_r2(args):
        vf, vja, l2, vja2, vi = args
        d_fj = dip_Vib(vf, vja, l2)
        d_ji = dip_A_to_X(vja2, vi)
        return d_fj * d_ji
    with Pool(10) as p:
        Dj_rel_r2 = p.map(calculate_dip_r2, dip_jobs_r2)

    for v_j_A in range(N_levels_A):
        Ej_eV = energies_A_eV[v_j_A]
        kappa_j = 1.0 / 700e-9  # Slow decay for A
        intermediate_states_list.append({
            "energia_eV": Ej_eV,
            "Dj_rel": Dj_rel_r2[v_j_A],
            "kappa_j": kappa_j,
            "path": f"A({v_j_A})"
        })

    # --- 4. Normalize and Convert to SI ---
    # We use (1 Debye)^2 as typical scale
    Dj_SI_typical = (3.33e-30)**2
    # Find maximum absolute Dj_rel for normalization
    max_abs_Dj_rel = max(abs(s["Dj_rel"]) for s in intermediate_states_list) if intermediate_states_list else 1.0
    if max_abs_Dj_rel == 0: max_abs_Dj_rel = 1.0  # Avoid division by zero

    print(f"Maximum |Dj_rel| found: {max_abs_Dj_rel:.2e}")

    for state in intermediate_states_list:
        # Normalize and scale
        Dj_norm = state["Dj_rel"] / max_abs_Dj_rel
        state["Dj_SI"] = Dj_norm * Dj_SI_typical
        # Convert energy to rad/s (using mpf)
        state['Ej_rad_s'] = omega_from_eV(state['energia_eV'])
        # Convert kappa to mpf
        state['kappa_j'] = mp.mpf(state['kappa_j'])

    print("Intermediate states built, normalized, and converted to SI.")
    # Print some states for checking
    # print("Example intermediate states:")
    # for i in [0, 1, N_levels_X, N_levels_X+1]:
    #     if i < len(intermediate_states_list):
    #         print(intermediate_states_list[i])


    # --- 5. Define Target and Pulse Parameters ---
    alpha_final_idx = v_f  # Index within energies_A_eV
    omega_f_final = omega_from_eV(energies_A_eV[alpha_final_idx])
    gamma_f_final = mp.mpf(1.0 / 700e-9)  # Final-state decay (mpf)
    final_params = {'omega_f': omega_f_final, 'gamma_f': gamma_f_final}

    # Initial-state energy (mpf)
    E_inicial_eV = mp.mpf(energies_X_eV[v_i])
    E_pump_total_eV = mp.mpf(energies_A_eV[alpha_final_idx]) - E_inicial_eV

    print(f"Target: |A, v={v_f}>")
    print(f"Total Pump Energy (Ef - Ei): {float(E_pump_total_eV):.4f} eV")

    t = 2000.0       # fs (Final evaluation time) - We use standard float here
    t0 = -1000.0     # fs (Pulse center)
    Tp = 100.0       # fs (Pulse duration)
    Te = 10.0        # fs (Entanglement time)
    tau = 0.0        # fs (Photon 1 delay)
    t_LNp = 0.0      # fs (Photon 2 delay)
    A_q = 1e-6       # m² (Quantization area)

    # --- 6. Non-degeneracy Scan ---
    asimetria_eV = np.linspace(-2.0, 2.0, 251)  # Numpy scan
    # Convert to mpf for calculations
    E1_array_mp = [(E_pump_total_eV / 2.0) + mp.mpf(a) for a in asimetria_eV]
    E2_array_mp = [(E_pump_total_eV / 2.0) - mp.mpf(a) for a in asimetria_eV]

    prob_array = []
    print("Starting non-degeneracy scan...")

    calculation_start_time = time.time()
    for E1, E2 in zip(E1_array_mp, E2_array_mp):
        # Ensure time parameters are standard floats for the functions
        prob = p_alpha_nd_modificado(
            t=float(t), t0=float(t0), Tp=float(Tp), Te=float(Te),
            E0_1_eV=E1, E0_2_eV=E2,
            final_state_params=final_params,
            intermediate_states_list=intermediate_states_list,
            t_LNp=float(t_LNp), tau=float(tau), A_q=float(A_q)
        )
        prob_array.append(prob)  # Already returns float

    print("Non-degeneracy scan completed.")
    calculation_time = time.time() - calculation_start_time
    total_time = time.time() - start_time
    print(f"Non-degeneracy scan computation time: {calculation_time:.2f} s")
    print(f"Total time: {total_time:.2f} s")

    # --- 7. Plot ---
    # Convert E1_array_mp to numpy for plotting
    E1_plot = np.array([float(e) for e in E1_array_mp])
    # Get the first and last elements from the list individually
    first_E2 = E2_array_mp[0]
    last_E2 = E2_array_mp[-1]
    # Now create the NumPy array with these two elements, converting them to float
    E2_plot_lims = np.array([float(first_E2), float(last_E2)])

    plt.figure()
    plt.plot(E1_plot, prob_array)

    # Check if there are positive values before using log scale
    prob_array_np = np.array(prob_array)
    if np.any(prob_array_np > 0):
        plt.yscale('log')
        # Adjust limits if needed for log scale
        min_prob = np.min(prob_array_np[prob_array_np > 0])
        max_prob = np.max(prob_array_np)
        if max_prob > min_prob:  # Avoid error if all values are equal
             plt.ylim(min_prob * 0.1, max_prob * 10)
    else:
        print("Warning: There are no positive probability values to plot on a log scale.")
        # We can use linear scale or leave as is
        # plt.yscale('linear')

    plt.xlabel(r'Photon 1 energy, $E_1$ (eV)')
    plt.ylabel(r'Excitation probability $P_f$')
    plt.title(f'Probability vs Non-degeneracy (for $|A, v={v_f}\rangle$)')
    ax2 = plt.gca().twiny()
    ax2.set_xlabel(r'Photon 2 energy, $E_2$ (eV)')
    ax2.set_xlim(E2_plot_lims[0], E2_plot_lims[1])  # Use computed limits
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.show()
