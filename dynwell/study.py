"""Linear stability scans along the VLP and VLP families (GOR, water cut, choke, tubing)."""
import numpy as np
from .model import WellModel, WellConfig

FAMILIES = {
    'gor': dict(title='VLP при разном газовом факторе (обводненность 0%, НКТ 62 мм, штуцер 10 мм)',
                cases=[(f'ГФ {v:g} м³/м³', dict(rsb_m3m3=v, rp_m3m3=v)) for v in (50, 75, 100, 150, 200)],
                base='ГФ 100 м³/м³'),
    'wc': dict(title='VLP при разной обводненности (ГФ 100 м³/м³, НКТ 62 мм, штуцер 10 мм)',
               cases=[(f'обв. {v:g}%', dict(fw_perc=v)) for v in (0, 20, 40, 60, 80)], base='обв. 0%'),
    'choke': dict(title='VLP при разном диаметре штуцера (ГФ 100 м³/м³, обв. 0%, НКТ 62 мм)',
                  cases=[(f'штуцер {v:g} мм', dict(d_choke_mm=v)) for v in (6, 8, 10, 14, 20)]
                  + [('без штуцера, Pу = 10 атм', dict(outlet='pwh', p_wh_atma=10.0))], base='штуцер 10 мм'),
    'tubing': dict(title='VLP при разном диаметре НКТ (ГФ 100 м³/м³, обв. 0%, штуцер 10 мм)',
                   cases=[(f'НКТ {v:g} мм', dict(D_mm=v)) for v in (50.3, 62, 76, 100.3)], base='НКТ 62 мм'),
}


LAM_FAST = 1e-2   # 1/s: modes faster than ~100 s are not well dynamics (acoustic or numerical)


def lead_eig(kw, q):
    """Steady state at rate q (Pres chosen so that the IPR passes through the VLP point) and its
    leading slow eigenvalue (|lambda| < LAM_FAST, max real part).  Fast modes are kept apart:
    near a switch of the drift closure the linearisation produces spurious modes with growth
    times of seconds, which are a property of the discretised non-smooth closure, not of the well."""
    m = WellModel(WellConfig().copy(**kw))
    y, r = m.steady_at_rate(q)
    w, J = m.eigen(y)
    d = m.diagnostics(y)
    slow = w[np.abs(w) < LAM_FAST]
    fast = w[np.abs(w) >= LAM_FAST]
    ws = slow[0] if slow.size else w[0]
    return dict(q=float(q), q_star=float(d['q_in_sm3day']), pwf=float(d['p_wf_atma']),
                pres=float(m.cfg.p_res_atma), re=float(ws.real), im=float(abs(ws.imag)),
                re_all=float(w[0].real), im_all=float(abs(w[0].imag)),
                fast_re=(float(fast.real.max()) if fast.size else None), res=float(r))


def flood_ratio_top(m, q):
    """Fv*|j|/v_flood in the top cell of the steady (marching) state at rate q. Above 1 the Shi
    closure is on its high-velocity branch (beta = Fv*alpha*|j|/v_flood > alpha)."""
    from . import core as C
    out = m.state_from_marching(q)
    y = out[0] if isinstance(out, tuple) else out
    S = C.cell_states(y, m.par, m.Tc, m.pcache.copy())
    d = m.diagnostics(y)
    jt = 0.5 * (d['j'][-2] + d['j'][-1])
    rg, rl, sg = S[-1, 2], S[-1, 3], S[-1, 9]
    drho = max(rl - rg, 1.0)
    vc = (sg * C.G_ACC * drho / rl ** 2) ** 0.25
    NB = m.par[C.I_D] ** 2 * C.G_ACC * drho / sg
    Ku = np.sqrt(142.0 / np.sqrt(NB) * (np.sqrt(1.0 + NB / (142.0 ** 2 * 0.008)) - 1.0))
    return float(m.par[C.I_FV] * abs(jt) / (Ku * np.sqrt(rl / rg) * vc))


def _argmin_refined(qs, arr):
    i = int(np.argmin(arr))
    if i == 0 or i == len(arr) - 1:
        return None
    c = np.polyfit(qs[i - 1:i + 2], arr[i - 1:i + 2], 2)
    return float(-c[1] / (2 * c[0])) if c[0] > 0 else float(qs[i])


def scan_curve(label, kw, q_max=150.0, n_eig=15):
    cfg = WellConfig().copy(**kw)
    m = WellModel(cfg)
    qs = np.linspace(2.0, q_max, 75)
    pwf = np.array([m.vlp(q) for q in qs])
    if np.argmin(pwf) >= len(qs) - 3 and q_max < 300:          # minimum beyond the range -> extend
        qs = np.linspace(2.0, 300.0, 100)
        pwf = np.array([m.vlp(q) for q in qs])
    pres = pwf + qs / cfg.pi_sm3dayatm
    fr = []
    for q in qs:
        try:
            fr.append(flood_ratio_top(m, q))
        except Exception:
            fr.append(float('nan'))
    fr = np.array(fr)
    q_flood = None
    idx = np.where(fr >= 1.0)[0]
    if idx.size and idx[0] > 0 and np.isfinite(fr[idx[0] - 1]):
        i = idx[0]
        q_flood = float(qs[i - 1] + (1.0 - fr[i - 1]) * (qs[i] - qs[i - 1]) / (fr[i] - fr[i - 1]))
    q_min = _argmin_refined(qs, pwf) or float(qs[np.argmin(pwf)])
    q_st = _argmin_refined(qs, pres)                           # None: no tangency with the IPR in range
    q_lo = q_st if q_st is not None else float(qs[0])
    grid = np.geomspace(max(q_lo * 1.04, 2.5), min(max(1.7 * q_min, 2.0 * q_lo), qs[-1]), n_eig)
    pts = []
    for q in grid:
        try:
            pts.append(lead_eig(kw, q))
        except Exception as e:                                  # keep going, record the failure
            pts.append(dict(q=float(q), re=float('nan'), im=float('nan'), err=repr(e)))
    good = sorted([p for p in pts if np.isfinite(p['re'])], key=lambda p: p['q'])
    extra = []
    for a, b in zip(good[:-1], good[1:]):                      # refine every sign change of Re(lambda)
        if (a['re'] > 0) != (b['re'] > 0):
            lo, hi = a, b
            for _ in range(3):
                mid = float(np.sqrt(lo['q'] * hi['q']))
                try:
                    e = lead_eig(kw, mid)
                except Exception:
                    break
                extra.append(e)
                if (e['re'] > 0) == (lo['re'] > 0):
                    lo = e
                else:
                    hi = e
    pts = sorted(pts + extra, key=lambda p: p['q'])
    return dict(label=label, kw=kw, pi=cfg.pi_sm3dayatm, qs=qs.tolist(), pwf=pwf.tolist(), pres=pres.tolist(),
                q_min=q_min, q_st=q_st, pres_min=float(pres.min()), pts=pts,
                q_flood=q_flood, flood_ratio_top=[float(x) for x in fr])


def _scan_job(args):
    label, kw = args
    try:
        return scan_curve(label, kw)
    except Exception as e:
        return dict(label=label, kw=kw, err=repr(e))


def classify(c):
    """Zones along a scanned curve: 'stable', 'osc' (oscillatory instability), 'static'."""
    qs = np.asarray(c['qs'])
    pwf = np.asarray(c['pwf'])
    q_st = c.get('q_st')
    q_lo = q_st if q_st is not None else qs[0]
    st = np.full(qs.size, 'static', dtype=object)
    above = qs >= q_lo
    hopf = []
    pts = [p for p in c.get('pts', []) if np.isfinite(p.get('re', np.nan))]
    if pts:
        qp = np.array([p['q'] for p in pts])
        re = np.array([p['re'] for p in pts])
        im = np.array([p['im'] for p in pts])
        r = np.interp(qs, qp, re)
        near = np.abs(qs[:, None] - qp[None, :]).argmin(axis=1)
        osc = im[near] > 1e-7
        st[above & (r < 0)] = 'stable'
        st[above & (r >= 0) & osc] = 'osc'
        st[above & (r >= 0) & ~osc] = 'aper'    # aperiodic growth right of the static limit
        for i in range(len(qp) - 1):
            if (re[i] > 0) != (re[i + 1] > 0):
                qz = qp[i] - re[i] * (qp[i + 1] - qp[i]) / (re[i + 1] - re[i])
                k = i if re[i] < 0 else i + 1
                per = 2 * np.pi / im[k] / 60 if im[k] > 1e-7 else np.inf
                hopf.append((float(qz), float(per)))
    else:
        st[above] = 'unknown'
    return qs, pwf, st, hopf, q_st


def summary_table(fam):
    rows = ['| кривая | минимум VLP, м³/сут | предел остановки (касание IPR), м³/сут | Pпл,min, атм | граница пульсаций, м³/сут | период у границы, мин | смена ветви замыкания у устья, м³/сут |',
            '|---|---|---|---|---|---|---|']
    for c in fam['curves']:
        if 'err' in c:
            rows.append(f"| {c['label']} | ошибка расчёта | | | | | |")
            continue
        qs, pwf, st, hopf, q_st = classify(c)
        hq = [h for h in hopf if np.isfinite(h[1])]
        rows.append('| {} | {:.0f} | {} | {:.1f} | {} | {} | {} |'.format(
            c['label'], c['q_min'], f'{q_st:.1f}' if q_st is not None else '< 2', c['pres_min'],
            ', '.join(f'{h[0]:.1f}' for h in hq) if hq else 'нет',
            ', '.join(f'{h[1]:.0f}' for h in hq) if hq else '',
            f"{c['q_flood']:.0f}" if c.get('q_flood') else 'нет'))
    return '\n'.join(rows)
