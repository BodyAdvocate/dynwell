"""
Numba kernels for the DynWell transient drift-flux well model.

Everything here works in SI units (Pa, K, kg, m, s).  Model parameters are
packed into one float64 array `par`; the indices are module-level constants.

Contents
  * black-oil PVT (Standing set, ported from unfpy / Unifloc 7 VBA)
  * cell flash: component masses (oil, water, total gas) per m3 -> p, phases
  * drift-flux closure (Shi et al. 2005) and a no-slip option
  * Churchill friction factor
  * homogeneous frozen choke (Sachdeva-type energy balance, critical flow by
    maximum mass flux) and its inverse
  * steady-state marching (VLP) with the same closures
  * right-hand side of the semi-discrete transient model (method of lines)
"""
import math

import numpy as np
from numba import njit

G_ACC = 9.81
P_SC = 101325.0
T_SC = 293.15
RHO_AIR = 1.205

# ---------------------------------------------------------------- par indices
I_GG, I_GO, I_GW, I_RSB, I_RP, I_PFACT, I_BFACT, I_MUFACT = 0, 1, 2, 3, 4, 5, 6, 7
I_RHO_OSC, I_RHO_WSC, I_RHO_GSC, I_FW = 8, 9, 10, 11
I_PRES, I_PI, I_D, I_AREA, I_EPS, I_DX, I_N = 12, 13, 14, 15, 16, 17, 18
I_OUTLET, I_PWH, I_PSEP, I_DCH, I_ACH, I_CD, I_KGAS, I_TWH = 19, 20, 21, 22, 23, 24, 25, 26
I_CLOS, I_A, I_B, I_FV, I_A1, I_A2 = 27, 28, 29, 30, 31, 32
I_SIGMA, I_IPR, I_PB_RES, I_RHOPROD, I_WO, I_WW, I_WG, I_SIN = 33, 34, 35, 36, 37, 38, 39, 40
I_GBLEND, I_FRIC_MULT, I_TRES = 41, 42, 43
I_CSM = 44   # smoothing width of the switches in the Shi closure (0 = original sharp form)
NPAR = 48


# ====================================================================== PVT
@njit(cache=True)
def _yg10(T_K, go):
    return 10.0 ** (1.225 + 0.001648 * T_K - 1.769 / go)


@njit(cache=True)
def rs_sat(p, T_K, par):
    """Saturated solution GOR (Standing), m3/m3, with pb calibration factor."""
    pe = p * 1e-6 * par[I_PFACT]
    if pe <= 0.0:
        return 0.0
    return par[I_GG] * (1.92 * pe / _yg10(T_K, par[I_GO])) ** 1.204


@njit(cache=True)
def pb_of_rs(rs, T_K, par):
    """Exact inverse of rs_sat: bubble point (Pa) of oil with solution GOR rs."""
    if rs <= 0.0:
        return 0.0
    pe = _yg10(T_K, par[I_GO]) / 1.92 * (rs / par[I_GG]) ** (1.0 / 1.204)
    return pe * 1e6 / par[I_PFACT]


@njit(cache=True)
def bo_sat(rs, T_K, par):
    f = 5.615 * rs * math.sqrt(par[I_GG] / par[I_GO]) + 2.25 * T_K - 575.0
    if f < 1.0:
        f = 1.0
    bo = 0.972 + 0.000147 * f ** 1.175
    return 1.0 + par[I_BFACT] * (bo - 1.0)


@njit(cache=True)
def co_oil(rs, T_K, pb, par):
    """Undersaturated oil compressibility, 1/Pa (Vasquez-Beggs evaluated at pb)."""
    A = (28.1 * rs + 30.6 * T_K - 1180.0 * par[I_GG] + 1784.0 / par[I_GO] - 10910.0) / 1e5
    if A < 0.005:
        A = 0.005
    pbe = pb * 1e-6 * par[I_PFACT]
    if pbe < 5.0:
        pbe = 5.0
    return A / pbe * 1e-6 * par[I_PFACT]


@njit(cache=True)
def z_kareem(Tpr, Ppr):
    a1, a2, a3, a4, a5 = 0.317842, 0.382216, -7.768354, 14.290531, 0.000002
    a6, a7, a8, a9, a10 = -0.004693, 0.096254, 0.16672, 0.96691, 0.063069
    a11, a12, a13, a14, a15 = -1.966847, 21.0581, -27.0246, 16.23, 207.783
    a16, a17, a18, a19 = -488.161, 176.29, 1.88453, 3.05921
    t = 1.0 / Tpr
    t2 = t * t
    t3 = t2 * t
    AA = (a1 * t * math.exp(a2 * (1.0 - t) ** 2) * Ppr) ** 2
    bb = a3 * t + a4 * t2 + a5 * t2 * t2 * t2 * Ppr ** 6
    CC = a9 + a8 * t * Ppr + a7 * t2 * Ppr ** 2 + a6 * t3 * Ppr ** 3
    dd = a10 * t * math.exp(a11 * (1.0 - t) ** 2)
    EE = a12 * t + a13 * t2 + a14 * t3
    FF = a15 * t + a16 * t2 + a17 * t3
    gg = a18 + a19 * t
    DPpr = dd * Ppr
    y = DPpr / ((1.0 + AA) / CC - AA * bb / CC ** 3)
    return DPpr * (1.0 + y + y * y - y ** 3) / (DPpr + EE * y * y - FF * y ** gg) / (1.0 - y) ** 3


@njit(cache=True)
def z_gas(p, T_K, par):
    gg = par[I_GG]
    Tpc = 93.3 + 180.0 * gg - 6.94 * gg * gg
    Ppc = (4.6 + 0.1 * gg - 0.258 * gg * gg) * 1e6
    if p < 1.0:
        p = 1.0
    ppr = p / Ppc
    if ppr > 25.0:
        ppr = 25.0
    return z_kareem(T_K / Tpc, ppr)


@njit(cache=True)
def bg_gas(p, T_K, par):
    return P_SC / p * T_K / T_SC * z_gas(p, T_K, par)


@njit(cache=True)
def bw_wat(p, T_K):
    f = 1.8 * T_K - 460.0
    psi = p * 1e-6 * 145.04
    dvwp = -1.95301e-9 * psi * f - 1.72834e-13 * psi * psi * f - 3.58922e-7 * psi - 2.25341e-10 * psi * psi
    dvwt = -1.0001e-2 + 1.33391e-4 * f + 5.50654e-7 * f * f
    return (1.0 + dvwp) * (1.0 + dvwt)


@njit(cache=True)
def mu_oil(rs, p, pb, T_K, par):
    """Beggs-Robinson dead + saturated, Vasquez-Beggs above pb; cP."""
    tF = T_K * 1.8 - 459.67
    x = tF ** (-1.163) * math.exp(13.108 - 6.591 / par[I_GO])
    mud = 10.0 ** x - 1.0
    rs_scf = rs * 5.614583
    a = 10.715 * (rs_scf + 100.0) ** (-0.515)
    b = 5.44 * (rs_scf + 150.0) ** (-0.338)
    mus = a * mud ** b
    if p > pb and pb > 0.0:
        pe = p * 1e-6 * par[I_PFACT]
        pbe = pb * 1e-6 * par[I_PFACT]
        m = 957.0 * pe ** 1.187 * math.exp(-11.513 - 0.01302 * pe)
        mus = mus * (pe / pbe) ** m
    return par[I_MUFACT] * mus


@njit(cache=True)
def mu_gas(p, T_K, z, par):
    r = 1.8 * T_K
    mwg = 28.966 * par[I_GG]
    gd = p * 1e-6 * mwg / (z * T_K * 8.31)
    a = (9.379 + 0.01607 * mwg) * r ** 1.5 / (209.2 + 19.26 * mwg + r)
    b = 3.448 + 986.4 / r + 0.01009 * mwg
    c = 2.447 - 0.2224 * b
    return 1e-4 * a * math.exp(b * gd ** c)


@njit(cache=True)
def mu_wat(p, T_K):
    tF = 1.8 * T_K - 460.0
    psi = p * 1e-6 * 145.04
    return 109.574 * tF ** (-1.12166) * (0.9994 + 4.0295e-5 * psi + 3.1062e-9 * psi * psi)


@njit(cache=True)
def sigma_liq(p, T_K, fw_insitu, par):
    if par[I_SIGMA] > 0.0:
        return par[I_SIGMA]
    api = 141.5 / par[I_GO] - 131.5
    tF = (T_K - 273.15) * 1.8 + 32.0
    psi = p * 1e-6 * 145.04
    st68 = 39.0 - 0.2571 * api
    st100 = 37.5 - 0.2571 * api
    if tF < 68.0:
        so = st68
    else:
        tst = min(tF, 100.0)
        so = st68 - (tst - 68.0) * (st68 - st100) / 32.0
    so = so * math.exp(-0.00086306 * psi)
    if so < 1.0:
        so = 1.0
    sw = 10.0 ** (-(1.19 + 0.01 * p * 1e-6)) * 1000.0
    return (so * (1.0 - fw_insitu) + sw * fw_insitu) / 1000.0


# ============================================================== cell flash
# The bubble-point transition is regularised with smooth max functions
#   free gas  F = smax(R - Rs(p), 0; EPS_R),  compression S = smax(p - pb_loc, 0; EPS_P)
# so that the pressure is a C1 function of the conserved masses (no kink in the
# mixture compressibility).  EPS_R = 0.2 m3/m3 corresponds to ~0.2-0.3 atm in pb.
EPS_R = 0.2
EPS_P = 2.0e4


@njit(cache=True)
def _smax(u, eps):
    return 0.5 * (u + math.sqrt(u * u + eps * eps))


@njit(cache=True)
def _vol_parts(p, Vosc, Vwsc, Vgsc, T_K, par, pbl, R):
    """Volumes (oil, water, free gas) per m3 of cell and dissolved GOR at pressure p."""
    if Vosc > 1e-14:
        rs = rs_sat(p, T_K, par)
        vgf = _smax(Vgsc - rs * Vosc, EPS_R * Vosc)
        rs_d = (Vgsc - vgf) / Vosc
        if rs_d < 0.0:
            rs_d = 0.0
        Sc = _smax(p - pbl, EPS_P)
        bo = bo_sat(rs_d, T_K, par) * math.exp(-co_oil(R, T_K, pbl, par) * Sc)
        vo = Vosc * bo
    else:
        rs_d = 0.0
        vgf = Vgsc
        vo = 0.0
        bo = 1.0
    z = z_gas(p, T_K, par)
    bg = P_SC / p * T_K / T_SC * z
    vg = vgf * bg
    bw = bw_wat(p, T_K)
    vw = Vwsc * bw
    return vo, vw, vg, rs_d, bo, bg, z, vgf


@njit(cache=True)
def _vol(p, Vosc, Vwsc, Vgsc, T_K, par, pbl, R):
    vo, vw, vg, rs_d, bo, bg, z, vgf = _vol_parts(p, Vosc, Vwsc, Vgsc, T_K, par, pbl, R)
    return vo + vw + vg


@njit(cache=True)
def _solve_p(Vosc, Vwsc, Vgsc, T_K, par, pbl, R, p0):
    """Safeguarded Newton in ln p for V(p) = 1 (V decreasing in p)."""
    PMIN = 2.0e3
    PMAX = 3.0e8
    xlo = math.log(PMIN)
    xhi = math.log(PMAX)
    if p0 < PMIN * 1.0001 or p0 > PMAX * 0.9999:
        p0 = 1.0e7
    x = math.log(p0)
    for it in range(120):
        p = math.exp(x)
        g = _vol(p, Vosc, Vwsc, Vgsc, T_K, par, pbl, R) - 1.0
        if abs(g) < 4e-16:
            return p
        if g > 0.0:
            xlo = x
        else:
            xhi = x
        h = 1e-7
        g2 = _vol(p * math.exp(h), Vosc, Vwsc, Vgsc, T_K, par, pbl, R) - 1.0
        dg = (g2 - g) / h
        if dg < 0.0:
            xn = x - g / dg
        else:
            xn = 0.5 * (xlo + xhi)
        if xn <= xlo or xn >= xhi:
            xn = 0.5 * (xlo + xhi)
        if abs(xn - x) < 1e-15:
            return math.exp(xn)
        if xhi - xlo < 1e-15:
            return math.exp(0.5 * (xlo + xhi))
        x = xn
    return math.exp(x)


@njit(cache=True)
def flash_cell(mo, mw, mg, T_K, p_guess, par):
    """Given component masses per m3 (oil, water, total gas) find pressure and phases.

    Returns p, alpha_g, rho_g, rho_l, w_o_l, w_w_l, w_gd_l, mu_l, mu_g, sigma
    """
    if mo < 0.0:
        mo = 0.0
    if mw < 0.0:
        mw = 0.0
    if mg < 0.0:
        mg = 0.0
    if mo + mw + mg <= 1e-12:
        mo = 1e-12
    Vosc = mo / par[I_RHO_OSC]
    Vwsc = mw / par[I_RHO_WSC]
    Vgsc = mg / par[I_RHO_GSC]
    if Vosc > 1e-14:
        R = Vgsc / Vosc
        pbl = pb_of_rs(R, T_K, par)
    else:
        R = 0.0
        pbl = 0.0
    p = _solve_p(Vosc, Vwsc, Vgsc, T_K, par, pbl, R, p_guess)
    vo, vw, vg, rs_d, bo, bg, z, vgf = _vol_parts(p, Vosc, Vwsc, Vgsc, T_K, par, pbl, R)
    vtot = vo + vw + vg
    alpha = vg / vtot
    rho_g = par[I_RHO_GSC] / bg
    m_gd = rs_d * Vosc * par[I_RHO_GSC]
    m_liq = mo + mw + m_gd
    vl = (vo + vw) / vtot
    if vl > 1e-12:
        rho_l = m_liq / vl
    else:
        rho_l = par[I_RHO_WSC]
    if m_liq > 0.0:
        wo = mo / m_liq
        ww = mw / m_liq
        wgd = m_gd / m_liq
    else:
        wo = 1.0 - par[I_FW]
        ww = par[I_FW]
        wgd = 0.0
    fw_in = vw / (vo + vw) if (vo + vw) > 0.0 else par[I_FW]
    pb_mu = pbl if pbl < p else p
    mu_o = mu_oil(rs_d, p, pb_mu, T_K, par)
    mu_l = mu_o * (1.0 - fw_in) + mu_wat(p, T_K) * fw_in
    mu_g = mu_gas(p, T_K, z, par)
    sig = sigma_liq(p, T_K, fw_in, par)
    return p, alpha, rho_g, rho_l, wo, ww, wgd, mu_l, mu_g, sig


# =========================================================== drift flux
@njit(cache=True)
def closure(alpha, j, rho_l, rho_g, sig, par):
    """Distribution parameter C0 and drift velocity vd (Shi et al. 2005 form)."""
    if par[I_CLOS] > 0.5:  # no-slip (homogeneous) option
        return 1.0, 0.0
    D = par[I_D]
    A = par[I_A]
    B = par[I_B]
    drho = rho_l - rho_g
    if drho < 1.0:
        drho = 1.0
    vc = (sig * G_ACC * drho / (rho_l * rho_l)) ** 0.25
    NB = D * D * G_ACC * drho / sig
    CKu = 142.0
    Cw = 0.008
    Ku = math.sqrt(CKu / math.sqrt(NB) * (math.sqrt(1.0 + NB / (CKu * CKu * Cw)) - 1.0))
    vsgf = Ku * math.sqrt(rho_l / rho_g) * vc
    eps = par[I_CSM]
    bj = par[I_FV] * alpha * abs(j) / vsgf
    a1 = par[I_A1]
    a2 = par[I_A2]
    if eps > 0.0:
        # smooth versions of max(alpha, bj), clip(gamma, 0, 1) and of the a1..a2 ramp:
        # removes the slope jumps that make the linearisation (and the VLP) kink when the
        # mixture velocity crosses the flooding velocity somewhere in the tubing
        d = bj - alpha
        beta = alpha + 0.5 * (d + math.sqrt(d * d + eps * eps))
        gam = (beta - B) / (1.0 - B)
        g0 = 0.5 * (gam + math.sqrt(gam * gam + eps * eps))
        gam = 0.5 * (g0 + 1.0 - math.sqrt((g0 - 1.0) * (g0 - 1.0) + eps * eps))
        C0 = A / (1.0 + (A - 1.0) * gam * gam)
        tr = (alpha - a1) / (a2 - a1)
        t0 = 0.5 * (tr + math.sqrt(tr * tr + eps * eps))
        wr = 0.5 * (t0 + 1.0 - math.sqrt((t0 - 1.0) * (t0 - 1.0) + eps * eps))
        K = (1.0 - wr) * 1.53 / C0 + wr * Ku
    else:
        beta = bj if bj > alpha else alpha
        gam = (beta - B) / (1.0 - B)
        if gam < 0.0:
            gam = 0.0
        elif gam > 1.0:
            gam = 1.0
        C0 = A / (1.0 + (A - 1.0) * gam * gam)
        if alpha <= a1:
            K = 1.53 / C0
        elif alpha >= a2:
            K = Ku
        else:
            K = 1.53 / C0 + (Ku - 1.53 / C0) * (alpha - a1) / (a2 - a1)
    num = (1.0 - alpha * C0) * C0 * K * vc
    den = alpha * C0 * math.sqrt(rho_g / rho_l) + 1.0 - alpha * C0
    vd = num / den * par[I_SIN]
    return C0, vd


@njit(cache=True)
def j_from_G(G, alpha, rho_l, rho_g, sig, par):
    """Mixture volumetric flux j from mixture mass flux G (drift-flux relation)."""
    j = G / (alpha * rho_g + (1.0 - alpha) * rho_l)
    C0 = 1.0
    vd = 0.0
    for it in range(60):
        C0, vd = closure(alpha, j, rho_l, rho_g, sig, par)
        jn = (G - (rho_g - rho_l) * alpha * vd) / (rho_l + (rho_g - rho_l) * alpha * C0)
        if abs(jn - j) <= 1e-14 * (1.0 + abs(jn)):
            j = jn
            break
        j = jn
    C0, vd = closure(alpha, j, rho_l, rho_g, sig, par)
    return j, C0, vd


@njit(cache=True)
def _jg_and_speed(alpha, j, rho_l, rho_g, sig, par):
    """Gas volumetric flux jg = alpha*(C0 j + vd) at fixed j and kinematic wave speed d jg/d alpha."""
    C0, vd = closure(alpha, j, rho_l, rho_g, sig, par)
    g = alpha * (C0 * j + vd)
    # centred secant over a finite interval -> continuous in alpha even where the
    # closure has slope discontinuities (a1, a2, clipping of gamma)
    da = 0.005
    ap = min(alpha + da, 0.999)
    am = max(alpha - da, 0.0)
    C0p, vdp = closure(ap, j, rho_l, rho_g, sig, par)
    C0m, vdm = closure(am, j, rho_l, rho_g, sig, par)
    c = (ap * (C0p * j + vdp) - am * (C0m * j + vdm)) / (ap - am)
    return g, c


@njit(cache=True)
def alpha_from_fluxes(jg, jl, rho_l, rho_g, sig, par):
    """Steady drift-flux holdup: solve jg = alpha*(C0*j + vd) for alpha."""
    j = jg + jl
    if jg <= 0.0:
        return 0.0
    lo = 0.0
    hi = 1.0 - 1e-12
    for it in range(200):
        a = 0.5 * (lo + hi)
        C0, vd = closure(a, j, rho_l, rho_g, sig, par)
        h = a * (C0 * j + vd) - jg
        if h > 0.0:
            hi = a
        else:
            lo = a
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


@njit(cache=True)
def f_churchill(Re, eps_D):
    if Re < 1e-6:
        Re = 1e-6
    A = (-2.457 * math.log((7.0 / Re) ** 0.9 + 0.27 * eps_D)) ** 16
    B = (37530.0 / Re) ** 16
    return 8.0 * ((8.0 / Re) ** 12 + 1.0 / (A + B) ** 1.5) ** (1.0 / 12.0)


@njit(cache=True)
def fric_grad(j, rho_m, mu_m, par):
    """Frictional pressure gradient (Pa/m), sign follows j."""
    D = par[I_D]
    mu = mu_m * 1e-3
    Re = rho_m * abs(j) * D / mu
    f = f_churchill(Re, par[I_EPS] / D)
    return par[I_FRIC_MULT] * f * rho_m * j * abs(j) / (2.0 * D)


# ================================================================== choke
@njit(cache=True)
def _choke_G(p1, y, x, rho_l, rho_g1, k):
    yk = y ** (1.0 / k)
    tl = (1.0 - x) * (1.0 - y) * p1 / rho_l
    tg = x * k / (k - 1.0) * (p1 / rho_g1) * (1.0 - y ** ((k - 1.0) / k))
    rho_m2 = 1.0 / (x / (rho_g1 * yk) + (1.0 - x) / rho_l)
    e = tl + tg
    if e < 0.0:
        e = 0.0
    return rho_m2 * math.sqrt(2.0 * e)


@njit(cache=True)
def choke_crit_ratio(x, rho_l, rho_g1, k):
    """Critical pressure ratio = argmax of throat mass flux (frozen homogeneous flow)."""
    if x <= 1e-9:
        return 1e-4
    a = 1e-4
    b = 0.9999
    gr = 0.6180339887498949
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = _choke_G(1.0, c, x, rho_l, rho_g1, k)
    fd = _choke_G(1.0, d, x, rho_l, rho_g1, k)
    for it in range(80):
        if fc > fd:
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = _choke_G(1.0, c, x, rho_l, rho_g1, k)
        else:
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = _choke_G(1.0, d, x, rho_l, rho_g1, k)
        if b - a < 1e-11:
            break
    return 0.5 * (a + b)


@njit(cache=True)
def choke_mdot(p1, p2, x, rho_l, T_K, par):
    """Mass flow (kg/s) through the choke for upstream p1, downstream p2."""
    if p1 <= p2:
        return 0.0
    rho_g1 = par[I_RHO_GSC] / bg_gas(p1, T_K, par)
    k = par[I_KGAS]
    # p1 enters G only through tl/tg scaling: G(p1, y) = sqrt(p1) * G(1, y) * f(rho) -> use rho at p1
    yc = choke_crit_ratio(x, rho_l, rho_g1, k)
    y = p2 / p1
    if y < yc:
        y = yc
    return par[I_CD] * par[I_ACH] * _choke_G(p1, y, x, rho_l, rho_g1, k)


@njit(cache=True)
def choke_p_up(mdot, p2, x, rho_l, T_K, par):
    """Inverse choke: upstream pressure that passes `mdot` (kg/s) to p2."""
    if mdot <= 0.0:
        gl = mdot / (par[I_CD] * par[I_ACH])
        return p2 - gl * gl / (2.0 * rho_l)
    lo = p2
    hi = p2 + 2.0e5
    for it in range(80):
        if choke_mdot(hi, p2, x, rho_l, T_K, par) > mdot:
            break
        lo = hi
        hi = p2 + 2.0 * (hi - p2)
    # bisection + secant (Illinois)
    flo = choke_mdot(lo, p2, x, rho_l, T_K, par) - mdot
    fhi = choke_mdot(hi, p2, x, rho_l, T_K, par) - mdot
    side = 0
    pm = 0.5 * (lo + hi)
    for it in range(200):
        pm = (lo * fhi - hi * flo) / (fhi - flo)
        if not (pm > lo and pm < hi):
            pm = 0.5 * (lo + hi)
        fm = choke_mdot(pm, p2, x, rho_l, T_K, par) - mdot
        if fm > 0.0:
            hi = pm
            fhi = fm
            if side == 1:
                flo *= 0.5
            side = 1
        else:
            lo = pm
            flo = fm
            if side == -1:
                fhi *= 0.5
            side = -1
        if hi - lo < 1e-12 * hi or abs(fm) < 1e-15 * mdot:
            break
    return pm


# ===================================================== produced stream props
@njit(cache=True)
def stream_state(p, T_K, qo, qw, Rp, par):
    """Phase volumetric fluxes etc. of the produced stream (std rates qo,qw m3/s).

    Uses the same regularised bubble-point transition as flash_cell.
    """
    rs_s = rs_sat(p, T_K, par)
    F = _smax(Rp - rs_s, EPS_R)          # free gas per std m3 of oil
    rs = Rp - F
    if rs < 0.0:
        rs = 0.0
    pb = pb_of_rs(Rp, T_K, par)
    bo = bo_sat(rs, T_K, par) * math.exp(-co_oil(Rp, T_K, pb, par) * _smax(p - pb, EPS_P))
    z = z_gas(p, T_K, par)
    bg = P_SC / p * T_K / T_SC * z
    bw = bw_wat(p, T_K)
    A = par[I_AREA]
    qgf = qo * F
    q_g = qgf * bg
    q_o = qo * bo
    q_w = qw * bw
    q_l = q_o + q_w
    ml = qo * (par[I_RHO_OSC] + rs * par[I_RHO_GSC]) + qw * par[I_RHO_WSC]
    rho_l = ml / q_l if q_l > 0.0 else par[I_RHO_WSC]
    rho_g = par[I_RHO_GSC] / bg
    fw_in = q_w / q_l if q_l > 0.0 else par[I_FW]
    pb_mu = pb if pb < p else p
    mu_l = mu_oil(rs, p, pb_mu, T_K, par) * (1.0 - fw_in) + mu_wat(p, T_K) * fw_in
    mu_g = mu_gas(p, T_K, z, par)
    sig = sigma_liq(p, T_K, fw_in, par)
    return q_g / A, q_l / A, rho_l, rho_g, mu_l, mu_g, sig, rs, bo, bg, bw, fw_in


@njit(cache=True)
def steady_grad(p, T_K, qo, qw, Rp, par):
    """dp/dz (z upward) of the steady produced stream and holdup."""
    jg, jl, rho_l, rho_g, mu_l, mu_g, sig, rs, bo, bg, bw, fw_in = stream_state(p, T_K, qo, qw, Rp, par)
    a = alpha_from_fluxes(jg, jl, rho_l, rho_g, sig, par)
    rho_m = a * rho_g + (1.0 - a) * rho_l
    mu_m = a * mu_g + (1.0 - a) * mu_l
    j = jg + jl
    dpdz = -rho_m * G_ACC * par[I_SIN] - fric_grad(j, rho_m, mu_m, par)
    return dpdz, a, rho_m


@njit(cache=True)
def march_down(p_top, z_pts, T_pts, qo, qw, Rp, par):
    """RK4 from the top (z_pts[-1]) to the bottom (z_pts[0]); returns p at z_pts."""
    n = z_pts.shape[0]
    p = np.empty(n)
    p[n - 1] = p_top
    for i in range(n - 1, 0, -1):
        h = z_pts[i - 1] - z_pts[i]  # negative
        Ta = T_pts[i]
        Tb = T_pts[i - 1]
        Tm = 0.5 * (Ta + Tb)
        pi = p[i]
        k1 = steady_grad(pi, Ta, qo, qw, Rp, par)[0]
        k2 = steady_grad(max(pi + 0.5 * h * k1, 1e4), Tm, qo, qw, Rp, par)[0]
        k3 = steady_grad(max(pi + 0.5 * h * k2, 1e4), Tm, qo, qw, Rp, par)[0]
        k4 = steady_grad(max(pi + h * k3, 1e4), Tb, qo, qw, Rp, par)[0]
        p[i - 1] = pi + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return p


@njit(cache=True)
def wellhead_pressure(qo, qw, Rp, par):
    """Wellhead (choke upstream) pressure for given standard rates."""
    if par[I_OUTLET] < 0.5:
        return par[I_PWH]
    T = par[I_TWH]
    mdot = qo * (par[I_RHO_OSC] + Rp * par[I_RHO_GSC]) + qw * par[I_RHO_WSC]
    p = max(par[I_PSEP] * 1.5, 1e6)
    for it in range(100):
        jg, jl, rho_l, rho_g, mu_l, mu_g, sig, rs, bo, bg, bw, fw_in = stream_state(p, T, qo, qw, Rp, par)
        mg = qo * (Rp - rs) * par[I_RHO_GSC]
        if mg < 0.0:
            mg = 0.0
        x = mg / mdot
        pn = choke_p_up(mdot, par[I_PSEP], x, rho_l, T, par)
        if abs(pn - p) < 1e-9 * pn:
            p = pn
            break
        p = 0.5 * (p + pn)
    return p


# ===================================================== transient RHS (MOL)
# state layout: y[4i] = G_i (face i, bottom of cell i), y[4i+1..4i+3] = m_o, m_w, m_g of cell i,
#               y[4N] = G_N (top face).  G: mixture mass flux kg/(m2 s); m: kg per m3 of pipe.

@njit(cache=True)
def cell_states(y, par, Tc, pcache):
    N = int(par[I_N])
    out = np.empty((N, 11))
    for i in range(N):
        r = flash_cell(y[4 * i + 1], y[4 * i + 2], y[4 * i + 3], Tc[i], pcache[i], par)
        pcache[i] = r[0]
        for c in range(10):
            out[i, c] = r[c]
        out[i, 10] = r[1] * r[2] + (1.0 - r[1]) * r[3]  # rho_m
    return out


@njit(cache=True)
def _blend(G, s_lo, s_hi, Geps):
    w = 0.5 * (1.0 + math.tanh(G / Geps))
    return w, 1.0 - w


@njit(cache=True)
def rhs_core(y, par, Tc, pcache, dydt, diag):
    """Semi-discrete transient drift-flux model. diag[k,:] receives face diagnostics."""
    N = int(par[I_N])
    dx = par[I_DX]
    S = cell_states(y, par, Tc, pcache)
    # columns of S: 0 p, 1 alpha, 2 rho_g, 3 rho_l, 4 wo, 5 ww, 6 wgd, 7 mu_l, 8 mu_g, 9 sig, 10 rho_m
    F = np.zeros((N + 1, 3))
    Geps = par[I_GBLEND]
    sinth = par[I_SIN]
    # ---------------- bottom face (k = 0): reservoir inflow, IPR
    G0 = y[0]
    if G0 >= 0.0:
        F[0, 0] = G0 * par[I_WO]
        F[0, 1] = G0 * par[I_WW]
        F[0, 2] = G0 * par[I_WG]
    else:
        rm = S[0, 10]
        F[0, 0] = G0 * y[1] / rm
        F[0, 1] = G0 * y[2] / rm
        F[0, 2] = G0 * y[3] / rm
    q_sc = G0 * par[I_AREA] / par[I_RHOPROD]  # m3/s of std liquid
    if par[I_IPR] < 0.5:
        p_wf = par[I_PRES] - q_sc / par[I_PI]
    else:
        pb = par[I_PB_RES]
        J = par[I_PI]
        q_b = J * (par[I_PRES] - pb)
        if q_sc <= q_b or pb <= 0.0:
            p_wf = par[I_PRES] - q_sc / J
        else:
            # composite Vogel: q = q_b + J*pb/1.8*(1 - 0.2 r - 0.8 r^2), r = p_wf/pb
            qv = J * pb / 1.8
            c = 1.0 - (q_sc - q_b) / qv
            if c < -0.0124:
                c = -0.0124
            r = (-0.2 + math.sqrt(0.04 + 3.2 * c)) / 1.6
            p_wf = r * pb
    j0, C00, vd0 = j_from_G(G0, S[0, 1], S[0, 3], S[0, 2], S[0, 9], par)
    mu_m0 = S[0, 1] * S[0, 8] + (1.0 - S[0, 1]) * S[0, 7]
    fr0 = fric_grad(j0, S[0, 10], mu_m0, par)
    dydt[0] = -(S[0, 0] - p_wf) / (0.5 * dx) - S[0, 10] * G_ACC * sinth - fr0
    diag[0, 0] = p_wf
    diag[0, 1] = j0
    # ---------------- internal faces
    for k in range(1, N):
        G = y[4 * k]
        lo = k - 1
        hi = k
        wl, wh = _blend(G, lo, hi, Geps)
        a = wl * S[lo, 1] + wh * S[hi, 1]
        rl = wl * S[lo, 3] + wh * S[hi, 3]
        rg = wl * S[lo, 2] + wh * S[hi, 2]
        sg = wl * S[lo, 9] + wh * S[hi, 9]
        mul = wl * S[lo, 7] + wh * S[hi, 7]
        mug = wl * S[lo, 8] + wh * S[hi, 8]
        j, C0, vd = j_from_G(G, a, rl, rg, sg, par)
        # gas volumetric flux upwinded by the sign of the kinematic (void) wave speed
        # c = d(jg)/d(alpha) at fixed j, not by the gas velocity: in co-current flow both
        # coincide (donor cell = lower cell); near flooding / counter-current states the
        # void wave may travel downwards while gas still rises, and gas-velocity upwinding
        # would then be anti-diffusive (checkerboard instability observed in tests).
        aL = S[lo, 1]
        aR = S[hi, 1]
        gL, cL = _jg_and_speed(aL, j, S[lo, 3], S[lo, 2], S[lo, 9], par)
        gR, cR = _jg_and_speed(aR, j, S[hi, 3], S[hi, 2], S[hi, 9], par)
        # upwinding with respect to the kinematic (void) wave speed, smooth switch
        cbar = 0.5 * (cL + cR)
        wk = 0.5 * (1.0 + math.tanh(cbar / 0.005))
        Jg = wk * gL + (1.0 - wk) * gR
        if Jg >= 0.0:
            fg = S[lo, 2] * Jg
        else:
            fg = S[hi, 2] * Jg
        Jl = j - Jg
        if Jl >= 0.0:
            src = lo
        else:
            src = hi
        fl = S[src, 3] * Jl
        F[k, 0] = fl * S[src, 4]
        F[k, 1] = fl * S[src, 5]
        F[k, 2] = fl * S[src, 6] + fg
        rho_f = 0.5 * (S[lo, 10] + S[hi, 10])
        mu_m = a * mug + (1.0 - a) * mul
        fr = fric_grad(j, rho_f, mu_m, par)
        dydt[4 * k] = -(S[hi, 0] - S[lo, 0]) / dx - rho_f * G_ACC * sinth - fr
        diag[k, 0] = 0.5 * (S[lo, 0] + S[hi, 0])
        diag[k, 1] = j
    # ---------------- top face (k = N): choke or fixed wellhead pressure
    GN = y[4 * N]
    t = N - 1
    jN, C0N, vdN = j_from_G(GN, S[t, 1], S[t, 3], S[t, 2], S[t, 9], par)
    if GN >= 0.0:
        jg = S[t, 1] * (C0N * jN + vdN)
        jl = jN - jg
        epsf = 1e-3 * (abs(GN) + 1e-3)
        phg = _smax(S[t, 2] * jg, epsf)
        phl = _smax(S[t, 3] * jl, epsf)
        x = phg / (phg + phl)
        F[N, 0] = (1.0 - x) * GN * S[t, 4]
        F[N, 1] = (1.0 - x) * GN * S[t, 5]
        F[N, 2] = (1.0 - x) * GN * S[t, 6] + x * GN
    else:
        x = S[t, 1] * S[t, 2] / S[t, 10]
        rm = S[t, 10]
        F[N, 0] = GN * y[4 * t + 1] / rm
        F[N, 1] = GN * y[4 * t + 2] / rm
        F[N, 2] = GN * y[4 * t + 3] / rm
    if par[I_OUTLET] < 0.5:
        p_wh = par[I_PWH]
    else:
        p_wh = choke_p_up(GN * par[I_AREA], par[I_PSEP], x, S[t, 3], par[I_TWH], par)
    mu_mN = S[t, 1] * S[t, 8] + (1.0 - S[t, 1]) * S[t, 7]
    frN = fric_grad(jN, S[t, 10], mu_mN, par)
    dydt[4 * N] = -(p_wh - S[t, 0]) / (0.5 * dx) - S[t, 10] * G_ACC * sinth - frN
    diag[N, 0] = p_wh
    diag[N, 1] = jN
    diag[N, 2] = x
    # ---------------- mass balances
    for i in range(N):
        for c in range(3):
            dydt[4 * i + 1 + c] = -(F[i + 1, c] - F[i, c]) / dx
    for k in range(N + 1):
        diag[k, 3] = F[k, 0]
        diag[k, 4] = F[k, 1]
        diag[k, 5] = F[k, 2]
    return S
