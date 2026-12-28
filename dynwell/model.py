"""
WellModel: Python front-end of the DynWell transient drift-flux model.

Units at the interface follow Unifloc conventions: atma, m3/day (std), degC, mm.
"""
import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from . import core as C

ATM = 101325.0
DAY = 86400.0


@dataclass
class WellConfig:
    # geometry / grid
    L_m: float = 2500.0          # vertical depth of perforations = tubing length
    D_mm: float = 62.0           # tubing ID (NKT-73)
    rough_m: float = 1e-4        # wall roughness (unfpy default)
    N: int = 100                 # number of cells
    # fluid (black oil, Standing set)
    gamma_gas: float = 0.8
    gamma_oil: float = 0.86
    gamma_wat: float = 1.0
    rsb_m3m3: float = 100.0
    rp_m3m3: float = 100.0       # producing GOR
    pb_atma: float = -1.0        # calibration (<=0: by correlation)
    bob_m3m3: float = -1.0
    muob_cP: float = -1.0
    fw_perc: float = 0.0         # water cut, %
    t_res_C: float = 90.0
    t_wh_C: float = 30.0         # fixed linear temperature profile res -> wellhead
    # reservoir
    p_res_atma: float = 250.0
    pi_sm3dayatm: float = 1.0
    ipr: str = 'linear'          # 'linear' | 'vogel'
    # outlet
    outlet: str = 'choke'        # 'choke' | 'pwh'
    p_wh_atma: float = 10.0      # used when outlet == 'pwh'
    d_choke_mm: float = 10.0
    p_sep_atma: float = 10.0     # downstream of the choke
    c_discharge: float = 0.826
    k_gas: float = 1.25
    # closure
    closure: str = 'shi'         # 'shi' | 'noslip'
    A: float = 1.2
    B: float = 0.3
    Fv: float = 1.0
    a1: float = 0.2
    a2: float = 0.4
    sigma_Nm: float = -1.0       # >0 overrides correlation
    fric_mult: float = 1.0
    G_blend: float = 0.05        # kg/m2/s, smoothing of donor switch at G = 0
    closure_eps: float = 0.0     # smoothing of the switches in the Shi closure (0 = sharp original)

    def copy(self, **kw):
        d = asdict(self)
        d.update(kw)
        return WellConfig(**d)


class WellModel:
    def __init__(self, cfg: WellConfig = None, **kw):
        self.cfg = (cfg or WellConfig()).copy(**kw)
        self._build()

    # ------------------------------------------------------------ setup
    def _build(self):
        c = self.cfg
        par = np.zeros(C.NPAR)
        par[C.I_GG] = c.gamma_gas
        par[C.I_GO] = c.gamma_oil
        par[C.I_GW] = c.gamma_wat
        rsb = min(c.rsb_m3m3, c.rp_m3m3)
        par[C.I_RSB] = rsb
        par[C.I_RP] = c.rp_m3m3
        par[C.I_PFACT] = 1.0
        par[C.I_BFACT] = 1.0
        par[C.I_MUFACT] = 1.0
        par[C.I_RHO_OSC] = 1000.0 * c.gamma_oil
        par[C.I_RHO_WSC] = 1000.0 * c.gamma_wat
        par[C.I_RHO_GSC] = C.RHO_AIR * c.gamma_gas
        fw = c.fw_perc / 100.0
        par[C.I_FW] = fw
        Tres = c.t_res_C + 273.15
        par[C.I_TRES] = Tres
        # calibration as in unfpy feed_calc_Standing
        if c.pb_atma > 0:
            pb_corr = C.pb_of_rs(rsb, Tres, par)
            par[C.I_PFACT] = pb_corr / (c.pb_atma * ATM)
        if c.bob_m3m3 > 0:
            par[C.I_BFACT] = (c.bob_m3m3 - 1.0) / (C.bo_sat(rsb, Tres, par) - 1.0)
        if c.muob_cP > 0:
            pbr = C.pb_of_rs(rsb, Tres, par)
            par[C.I_MUFACT] = c.muob_cP / C.mu_oil(rsb, pbr, pbr, Tres, par)
        par[C.I_PRES] = c.p_res_atma * ATM
        par[C.I_PI] = c.pi_sm3dayatm / DAY / ATM
        D = c.D_mm / 1000.0
        par[C.I_D] = D
        par[C.I_AREA] = math.pi * D * D / 4.0
        par[C.I_EPS] = c.rough_m
        par[C.I_N] = c.N
        par[C.I_DX] = c.L_m / c.N
        par[C.I_OUTLET] = 1.0 if c.outlet == 'choke' else 0.0
        par[C.I_PWH] = c.p_wh_atma * ATM
        par[C.I_PSEP] = c.p_sep_atma * ATM
        par[C.I_DCH] = c.d_choke_mm / 1000.0
        par[C.I_ACH] = math.pi * (c.d_choke_mm / 1000.0) ** 2 / 4.0
        par[C.I_CD] = c.c_discharge
        par[C.I_KGAS] = c.k_gas
        par[C.I_TWH] = c.t_wh_C + 273.15
        par[C.I_CLOS] = 0.0 if c.closure == 'shi' else 1.0
        par[C.I_A] = c.A
        par[C.I_B] = c.B
        par[C.I_FV] = c.Fv
        par[C.I_A1] = c.a1
        par[C.I_A2] = c.a2
        par[C.I_SIGMA] = c.sigma_Nm
        par[C.I_IPR] = 1.0 if c.ipr == 'vogel' else 0.0
        par[C.I_PB_RES] = C.pb_of_rs(rsb, Tres, par)
        rho_prod = (1 - fw) * par[C.I_RHO_OSC] + fw * par[C.I_RHO_WSC] + (1 - fw) * c.rp_m3m3 * par[C.I_RHO_GSC]
        par[C.I_RHOPROD] = rho_prod
        par[C.I_WO] = (1 - fw) * par[C.I_RHO_OSC] / rho_prod
        par[C.I_WW] = fw * par[C.I_RHO_WSC] / rho_prod
        par[C.I_WG] = (1 - fw) * c.rp_m3m3 * par[C.I_RHO_GSC] / rho_prod
        par[C.I_SIN] = 1.0
        par[C.I_GBLEND] = c.G_blend
        par[C.I_CSM] = c.closure_eps
        par[C.I_FRIC_MULT] = c.fric_mult
        self.par = par
        N = c.N
        self.N = N
        self.dx = c.L_m / N
        self.zf = np.linspace(0.0, c.L_m, N + 1)
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        Twh = c.t_wh_C + 273.15
        self.Tf = Tres + (Twh - Tres) * self.zf / c.L_m
        self.Tc = Tres + (Twh - Tres) * self.zc / c.L_m
        # interleaved z/T for marching: faces and centres
        self.z2 = np.linspace(0.0, c.L_m, 2 * N + 1)
        self.T2 = Tres + (Twh - Tres) * self.z2 / c.L_m
        self.pcache = np.full(N, 1.0e7)
        self.n = 4 * N + 1
        self.idx_G = np.arange(0, 4 * N + 1, 4)
        self.idx_m = np.array([4 * i + 1 + k for i in range(N) for k in range(3)])
        self._diag = np.zeros((N + 1, 6))

    def set(self, **kw):
        self.cfg = self.cfg.copy(**kw)
        self._build()
        return self

    @property
    def pb_res_atma(self):
        return self.par[C.I_PB_RES] / ATM

    # --------------------------------------------------------- steady VLP
    def std_rates(self, q_liq_sm3day):
        fw = self.par[C.I_FW]
        q = q_liq_sm3day / DAY
        return q * (1 - fw), q * fw

    def p_wh_steady(self, q_liq_sm3day):
        qo, qw = self.std_rates(q_liq_sm3day)
        return C.wellhead_pressure(qo, qw, self.cfg.rp_m3m3, self.par) / ATM

    def vlp_profile(self, q_liq_sm3day, p_wh_atma=None):
        """Steady marching from the wellhead down; returns p at faces+centres (Pa)."""
        qo, qw = self.std_rates(q_liq_sm3day)
        if p_wh_atma is None:
            pwh = C.wellhead_pressure(qo, qw, self.cfg.rp_m3m3, self.par)
        else:
            pwh = p_wh_atma * ATM
        p2 = C.march_down(pwh, self.z2, self.T2, qo, qw, self.cfg.rp_m3m3, self.par)
        return p2

    def vlp(self, q_liq_sm3day, p_wh_atma=None):
        """Bottom-hole pressure (atma) needed to lift q at the wellhead/choke condition."""
        return self.vlp_profile(q_liq_sm3day, p_wh_atma)[0] / ATM

    def vlp_curve(self, q_arr, p_wh_atma=None):
        return np.array([self.vlp(q, p_wh_atma) for q in q_arr])

    def holdup_profile_steady(self, q_liq_sm3day):
        qo, qw = self.std_rates(q_liq_sm3day)
        p2 = self.vlp_profile(q_liq_sm3day)
        a = np.array([C.steady_grad(p2[2 * i + 1], self.Tc[i], qo, qw, self.cfg.rp_m3m3, self.par)[1]
                      for i in range(self.N)])
        return p2[1::2], a

    # ----------------------------------------------------- discrete state
    def state_from_marching(self, q_liq_sm3day, p_wh_atma=None):
        qo, qw = self.std_rates(q_liq_sm3day)
        par = self.par
        p2 = self.vlp_profile(q_liq_sm3day, p_wh_atma)
        pc = p2[1::2]
        y = np.zeros(self.n)
        mdot = qo * (par[C.I_RHO_OSC] + self.cfg.rp_m3m3 * par[C.I_RHO_GSC]) + qw * par[C.I_RHO_WSC]
        G = mdot / par[C.I_AREA]
        for i in range(self.N):
            p = pc[i]
            T = self.Tc[i]
            jg, jl, rho_l, rho_g, mu_l, mu_g, sig, rs, bo, bg, bw, fw_in = C.stream_state(
                p, T, qo, qw, self.cfg.rp_m3m3, par)
            a = C.alpha_from_fluxes(jg, jl, rho_l, rho_g, sig, par)
            al = 1.0 - a
            fo = 1.0 - fw_in
            m_o = al * fo * par[C.I_RHO_OSC] / bo
            m_gd = al * fo * rs * par[C.I_RHO_GSC] / bo
            m_w = al * fw_in * par[C.I_RHO_WSC] / bw
            m_gf = a * par[C.I_RHO_GSC] / bg
            y[4 * i] = G
            y[4 * i + 1] = m_o
            y[4 * i + 2] = m_w
            y[4 * i + 3] = m_gd + m_gf
            self.pcache[i] = p
        y[4 * self.N] = G
        return y

    # ------------------------------------------------------------- RHS
    def rhs(self, t, y):
        dydt = np.empty_like(y)
        C.rhs_core(y, self.par, self.Tc, self.pcache, dydt, self._diag)
        return dydt

    def diagnostics(self, y):
        dydt = np.empty_like(y)
        diag = np.zeros((self.N + 1, 6))
        pc = self.pcache.copy()
        S = C.rhs_core(y, self.par, self.Tc, pc, dydt, diag)
        A = self.par[C.I_AREA]
        out = dict(
            p_cell_atma=S[:, 0] / ATM, alpha=S[:, 1], rho_m=S[:, 10],
            p_wf_atma=diag[0, 0] / ATM, p_wh_atma=diag[-1, 0] / ATM, x_out=diag[-1, 2],
            q_in_sm3day=y[0] * A / self.par[C.I_RHOPROD] * DAY,
            q_out_liq_sm3day=(diag[-1, 3] / self.par[C.I_RHO_OSC] + diag[-1, 4] / self.par[C.I_RHO_WSC]) * A * DAY,
            q_out_gas_sm3day=diag[-1, 5] / self.par[C.I_RHO_GSC] * A * DAY,
            mdot_out=y[-1] * A, mdot_in=y[0] * A, dydt=dydt, j=diag[:, 1],
        )
        return out

    # ------------------------------------------------------ scaling
    def scales(self, y):
        s = np.ones(self.n)
        s[self.idx_G] = max(np.max(np.abs(y[self.idx_G])), 1.0)
        s[self.idx_m] = np.maximum(np.abs(y[self.idx_m]), 1.0)
        return s

    def res_scale(self, y):
        G = max(abs(y[0]), 1.0)
        r = np.ones(self.n)
        r[self.idx_m] = self.dx / G
        r[self.idx_G] = 1.0 / (1000.0 * C.G_ACC)
        return r

    # --------------------------------------------------------- Jacobian
    def jacobian(self, y, central=True, rel=1e-7):
        n = self.n
        J = np.empty((n, n))
        f0 = None if central else self.rhs(0.0, y)
        s = self.scales(y)
        yy = y.copy()
        is_mass = np.zeros(n, dtype=bool)
        is_mass[self.idx_m] = True
        for k in range(n):
            h = rel * max(abs(y[k]), 1e-3 * s[k])
            yy[k] = y[k] + h
            fp = self.rhs(0.0, yy)
            if central and not (is_mass[k] and y[k] - h < 0.0):
                yy[k] = y[k] - h
                fm = self.rhs(0.0, yy)
                J[:, k] = (fp - fm) / (2 * h)
            else:
                if f0 is None:
                    f0 = self.rhs(0.0, y)
                J[:, k] = (fp - f0) / h
            yy[k] = y[k]
        self.rhs(0.0, y)  # refresh pressure cache at y
        return J

    def sparsity(self, bw=12):
        n = self.n
        S = lil_matrix((n, n), dtype=np.int8)
        for i in range(n):
            lo = max(0, i - bw)
            hi = min(n, i + bw + 1)
            S[i, lo:hi] = 1
        return S.tocsc()

    # ----------------------------------------------------- steady solve
    def solve_steady(self, y0, tol=1e-10, maxit=40, verbose=False):
        y = y0.copy()
        rs = self.res_scale(y)
        f = self.rhs(0.0, y)
        r = np.max(np.abs(f * rs))
        for it in range(maxit):
            if r < tol:
                break
            J = self.jacobian(y, central=False)
            dy = np.linalg.solve(J, -f)
            lam = 1.0
            ok = False
            for ls in range(30):
                yn = y + lam * dy
                yn[self.idx_m] = np.maximum(yn[self.idx_m], 0.0)
                fn = self.rhs(0.0, yn)
                rn = np.max(np.abs(fn * rs))
                if np.isfinite(rn) and rn < (1.0 - 1e-4 * lam) * r:
                    ok = True
                    break
                lam *= 0.5
            if not ok:
                if verbose:
                    print('line search failed', it, r)
                y = yn
                f = self.rhs(0.0, y)
                r = np.max(np.abs(f * rs))
                continue
            y, f, r = yn, fn, rn
            if verbose:
                print(f'newton it {it}: res={r:.3e} lam={lam}')
        self.rhs(0.0, y)
        return y, r

    def steady_at_rate(self, q_liq_sm3day, set_pres_from_vlp=True, verbose=False):
        """Steady discrete state near the marching solution at rate q.

        If set_pres_from_vlp, p_res is chosen so that the IPR passes through (q, VLP(q)).
        """
        if set_pres_from_vlp:
            pwf = self.vlp(q_liq_sm3day)
            if self.cfg.ipr == 'linear':
                p_res = pwf + q_liq_sm3day / self.cfg.pi_sm3dayatm
            else:
                p_res = self._pres_vogel(q_liq_sm3day, pwf)
            self.set(p_res_atma=p_res)
        y0 = self.state_from_marching(q_liq_sm3day)
        y, r = self.solve_steady(y0, verbose=verbose)
        return y, r

    def _pres_vogel(self, q, pwf):
        from scipy.optimize import brentq

        def qv(pres):
            m = WellModel(self.cfg.copy(p_res_atma=pres))
            # ipr q at pwf
            J = self.cfg.pi_sm3dayatm
            pb = m.pb_res_atma
            qb = J * (pres - pb)
            if pwf >= pb or pb <= 0:
                return J * (pres - pwf) - q
            r = pwf / pb
            return qb + J * pb / 1.8 * (1 - 0.2 * r - 0.8 * r * r) - q
        return brentq(qv, pwf, pwf + 10 * q / self.cfg.pi_sm3dayatm + 500)

    # ---------------------------------------------------- linear stability
    def eigen(self, y, vectors=False):
        J = self.jacobian(y, central=True)
        if vectors:
            w, v = np.linalg.eig(J)
            o = np.argsort(-w.real)
            return w[o], v[:, o], J
        w = np.linalg.eigvals(J)
        o = np.argsort(-w.real)
        return w[o], J

    # ------------------------------------------------------- transient
    def jacobian_banded(self, y, bw=7, rel=1e-7):
        """Grouped forward-difference Jacobian exploiting the banded structure."""
        n = self.n
        f0 = self.rhs(0.0, y)
        s = self.scales(y)
        h = rel * np.maximum(np.abs(y), 1e-3 * s)
        stride = 2 * bw + 1
        rows, cols, vals = [], [], []
        for g in range(stride):
            ks = np.arange(g, n, stride)
            yy = y.copy()
            yy[ks] += h[ks]
            fp = self.rhs(0.0, yy)
            df = fp - f0
            for k in ks:
                lo = max(0, k - bw)
                hi = min(n, k + bw + 1)
                r = np.arange(lo, hi)
                rows.append(r)
                cols.append(np.full(r.size, k))
                vals.append(df[lo:hi] / h[k])
        self.rhs(0.0, y)
        from scipy.sparse import csc_matrix
        return csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def simulate_bdf2(self, y0, t_end, dt=2.0, out_every=30.0, schedule=None, newton_tol=1e-9,
                      max_newton=10, dt_min=1e-3, verbose=False, stop=None, accept_tol=1e-5, accept_tol_small=1e-3, max_wall_s=None):
        """Variable-step BDF2 with damped Newton and banded FD Jacobian.

        BDF2 damps the (irrelevant) acoustic modes and keeps second-order accuracy for the
        slow density-wave / heading dynamics.  The step is adapted to the Newton effort
        (dt is the maximum step).  schedule(t, model) may modify model.par in time.
        stop(t, y, model) -> True ends the run early (e.g. well died).
        """
        from scipy.sparse import identity
        from scipy.sparse.linalg import splu
        n = self.n
        I = identity(n, format='csc')
        s = self.scales(y0)
        idx_m = self.idx_m
        idx_G = self.idx_G
        t = 0.0
        if schedule is not None:
            schedule(t, self)
        y_nm1 = None
        h_prev = None
        y_n = y0.copy()
        J = self.jacobian_banded(y_n)
        lu = None
        lu_c = None
        rec_t, rec_y = [0.0], [y_n.copy()]
        next_out = out_every
        nsteps = 0
        nfail = 0
        nsoft = 0
        h = dt
        Gs = max(np.max(np.abs(y0[idx_G])), 10.0)
        import time as _time
        _wall0 = _time.time()
        wall_stop = False
        while t < t_end - 1e-9:
            if max_wall_s is not None and _time.time() - _wall0 > max_wall_s:
                wall_stop = True
                break
            h = min(h, t_end - t)
            if y_nm1 is None:
                a1, a2, c = 1.0, 0.0, 1.0
                ypred = y_n.copy()
            else:
                w = h / h_prev
                a1 = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
                a2 = -w * w / (1.0 + 2.0 * w)
                c = (1.0 + w) / (1.0 + 2.0 * w)
                ypred = y_n + w * (y_n - y_nm1)
            if schedule is not None:
                schedule(t + h, self)
            base = a1 * y_n + (a2 * y_nm1 if y_nm1 is not None else 0.0)
            y = ypred
            y[idx_m] = np.maximum(y[idx_m], 0.0)
            conv = False
            err = np.inf
            n_ref = 0
            err_prev = np.inf
            it = 0
            try:
                if lu is None or abs(lu_c - c * h) > 1e-12 * h:
                    lu = splu((I - (c * h) * J).tocsc())
                    lu_c = c * h
                R = y - base - c * h * self.rhs(t + h, y)
                err = np.max(np.abs(R) / s)
                for it in range(max_newton):
                    if not np.isfinite(err):
                        break
                    if err < newton_tol:
                        conv = True
                        break
                    if it > 0 and err > 0.3 * err_prev and n_ref < 2:
                        J = self.jacobian_banded(y)
                        lu = splu((I - (c * h) * J).tocsc())
                        lu_c = c * h
                        n_ref += 1
                    dy = lu.solve(-R)
                    # damping: masses may not drop by more than 50 % per iteration,
                    # mass-flux updates limited to the flux scale
                    lam = 1.0
                    dm = dy[idx_m]
                    ym = y[idx_m]
                    neg = dm < -0.5 * ym - 1e-12
                    if np.any(neg):
                        lam = min(lam, np.min((0.5 * ym[neg] + 1e-12) / (-dm[neg])))
                    dG = np.max(np.abs(dy[idx_G]))
                    if dG > Gs:
                        lam = min(lam, Gs / dG)
                    err_prev = err
                    for ls in range(6):
                        yt = y + lam * dy
                        yt[idx_m] = np.maximum(yt[idx_m], 0.0)
                        Rt = yt - base - c * h * self.rhs(t + h, yt)
                        et = np.max(np.abs(Rt) / s)
                        if np.isfinite(et) and (et < 2.0 * err or ls == 5):
                            break
                        lam *= 0.5
                    y, R, err = yt, Rt, et
                if not conv and np.isfinite(err) and err < newton_tol:
                    conv = True
            except (RuntimeError, ZeroDivisionError, FloatingPointError, ValueError) as e:
                conv = False
                err = np.inf
                self._last_exc = (t, y.copy(), repr(e))
            # soft acceptance: near-converged Newton (kinks in the closure / flash) instead of
            # collapsing the time step; stricter tolerance is restored on the next step
            if (not conv) and np.isfinite(err) and (err < accept_tol or (h < 8 * dt_min and err < accept_tol_small)):
                conv = True
                nsoft += 1
            if not conv:
                nfail += 1
                h = 0.5 * h
                if h < dt_min:
                    if verbose:
                        print('time step below dt_min at t =', t, '-> stop')
                    break
                y_nm1 = None
                J = self.jacobian_banded(y_n)
                lu = None
                if verbose and nfail % 10 == 1:
                    print(f'  newton failure #{nfail} at t={t:.1f} s, err={err:.2e} -> dt={h:.3g}', flush=True)
                continue
            if it >= 5 and n_ref == 0:
                J = self.jacobian_banded(y)
                lu = None
            y_nm1 = y_n
            y_n = y
            h_prev = h
            t += h
            nsteps += 1
            # step-size control by Newton effort
            if it <= 2:
                h = min(dt, 1.4 * h)
            elif it >= 6:
                h = 0.6 * h
            if verbose and nsteps % 2000 == 0:
                print(f'  t={t/3600:.2f} h, dt={h_prev:.3g}, newton it={it}, p_wf~{self.diagnostics(y_n)["p_wf_atma"]:.2f}', flush=True)
            if t >= next_out - 1e-9 or t >= t_end - 1e-9:
                rec_t.append(t)
                rec_y.append(y_n.copy())
                next_out += out_every
                if stop is not None and stop(t, y_n, self):
                    break
        Y = np.array(rec_y).T
        T = np.array(rec_t)
        rec = dict(t=T, y=Y, nsteps=nsteps, nfail=nfail, wall_stop=wall_stop)
        keys = ['p_wf_atma', 'p_wh_atma', 'q_in_sm3day', 'q_out_liq_sm3day', 'q_out_gas_sm3day', 'x_out']
        for k in keys:
            rec[k] = np.empty(T.size)
        rec['alpha'] = np.empty((T.size, self.N))
        rec['p_cell'] = np.empty((T.size, self.N))
        for i in range(T.size):
            if schedule is not None:
                schedule(T[i], self)
            d = self.diagnostics(Y[:, i])
            for k in keys:
                rec[k][i] = d[k]
            rec['alpha'][i] = d['alpha']
            rec['p_cell'][i] = d['p_cell_atma']
        return rec

    def simulate(self, y0, t_end, n_out=600, rtol=1e-6, max_step=60.0, events=None,
                 schedule=None, method='BDF'):
        """Integrate the semi-discrete model. schedule: callable(t, model) to change par in time."""
        s = self.scales(y0)
        atol = 1e-8 * s
        t_eval = np.linspace(0.0, t_end, n_out)
        if schedule is None:
            fun = self.rhs
        else:
            def fun(t, y):
                schedule(t, self)
                return self.rhs(t, y)
        sol = solve_ivp(fun, (0.0, t_end), y0, method=method, t_eval=t_eval, rtol=rtol, atol=atol,
                        jac_sparsity=self.sparsity(), max_step=max_step, events=events)
        rec = dict(t=sol.t, y=sol.y, status=sol.status, message=sol.message, nfev=sol.nfev)
        keys = ['p_wf_atma', 'p_wh_atma', 'q_in_sm3day', 'q_out_liq_sm3day', 'q_out_gas_sm3day', 'x_out']
        for k in keys:
            rec[k] = np.empty(sol.t.size)
        rec['alpha'] = np.empty((sol.t.size, self.N))
        rec['p_cell'] = np.empty((sol.t.size, self.N))
        for i in range(sol.t.size):
            if schedule is not None:
                schedule(sol.t[i], self)
            d = self.diagnostics(sol.y[:, i])
            for k in keys:
                rec[k][i] = d[k]
            rec['alpha'][i] = d['alpha']
            rec['p_cell'][i] = d['p_cell_atma']
        return rec
