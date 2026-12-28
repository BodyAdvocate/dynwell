"""Transient runs at selected operating points and the 'dynamic VLP' (min / max / mean like OLGA)."""
import json
import numpy as np
from .model import WellModel, WellConfig

STATUS_RU = {'stable': 'устойчиво, возмущение затухает', 'decaying': 'затухающие колебания',
             'pulsations': 'пульсации (устойчивый цикл или рост)', 'died': 'скважина глохнет',
             'dying': 'скважина глохнет: вынос жидкости прекратился, Pзаб растёт к Pпл',
             'numerics': 'колебания растут'}

SERIES = ('pwf', 'pwh', 'qin', 'qout', 'qgas', 'vliq')


def analyze(t, s, q, t_end_s, died=False):
    """Status and min / max / mean statistics of a transient run.

    Complete run: statistics over the last quarter of the requested period, status from the Pwf
    amplitude in the last quarter compared with the quarter before.
    Run stopped early (the integrator gives up in the phase where liquid outflow stops and the top
    of the tubing dries out): statistics over the second half of the computed interval, status
    'dying' when liquid outflow has stopped and the inflow keeps falling at the end, else 'numerics'."""
    t = np.asarray(t, float)
    pwf = np.asarray(s['pwf'], float)
    st = {'t_end_h': float(t[-1] / 3600.0)}
    if died:
        status = 'died'
        w = t >= 0.5 * t[-1]
    elif t[-1] >= 0.98 * t_end_s:
        w = t >= t[-1] - 0.25 * t_end_s
        w1 = (t >= t[-1] - 0.5 * t_end_s) & ~w
        A2, A1 = np.ptp(pwf[w]), np.ptp(pwf[w1])
        status = 'stable' if A2 < 0.2 else ('pulsations' if A2 >= 0.8 * A1 else 'decaying')
    else:
        w = t >= 0.5 * t[-1]
        tail = t >= t[-1] - 1800.0
        qin, qout = np.asarray(s['qin'], float), np.asarray(s['qout'], float)
        dying = (qout[tail].max() < 0.05 * q) and (qin[-1] < 0.4 * q) and (qin[-1] < qin[tail][0])
        if dying:
            status = 'dying'
        else:
            # stopped by the wall-clock limit or the integrator but already on a cycle: judge by the
            # computed part (last quarter against the quarter before)
            Tc = t[-1]
            w = t >= 0.75 * Tc
            w1 = (t >= 0.5 * Tc) & ~w
            A2, A1 = np.ptp(pwf[w]), np.ptp(pwf[w1])
            status = 'pulsations' if (Tc >= 3 * 3600.0 and A2 >= 0.2 and A2 >= 0.8 * A1) else 'numerics'
    st['period_min'] = None
    if t[-1] >= 3600.0 and np.sum(w) >= 5:
        for key in SERIES:
            a = np.asarray(s[key], float)[w]
            st[key + '_min'], st[key + '_max'], st[key + '_mean'] = float(a.min()), float(a.max()), float(a.mean())
        st['qin_end'], st['pwf_end'] = float(s['qin'][-1]), float(pwf[-1])
        dev = pwf[w] - pwf[w].mean()
        ups = np.sum((dev[:-1] < 0) & (dev[1:] >= 0))
        if ups >= 2 and np.ptp(pwf[w]) >= 0.2 and status in ('pulsations', 'decaying'):
            st['period_min'] = float((t[w][-1] - t[w][0]) / ups / 60.0)
    st['status'] = status
    return st


def run_point(kw, q, out_path, t_end_h=20.0, dt=2.0, out_every=60.0, amp=0.01, max_wall_s=None):
    """Steady state at q with Pres from the VLP/IPR intersection, perturbation along the leading
    eigenvector (amp = max relative change of cell masses), BDF2 run for t_end_h hours.
    max_wall_s limits the wall-clock time of the run (the computed part is kept)."""
    cfg = WellConfig().copy(**kw)
    m = WellModel(cfg)
    y, r = m.steady_at_rate(q)
    d0 = m.diagnostics(y)
    w, v, J = m.eigen(y, vectors=True)
    vr = np.real(v[:, 0])
    eps = amp / max(np.max(np.abs(vr[m.idx_m]) / np.maximum(y[m.idx_m], 1.0)), 1e-30)
    y0 = y + eps * vr
    y0[m.idx_m] = np.maximum(y0[m.idx_m], 0.0)
    died = {'flag': False}

    def stop(t, yy, mm):
        if mm.diagnostics(yy)['q_in_sm3day'] < 0.05 * q:
            died['flag'] = True
            return True
        return False

    rec = m.simulate_bdf2(y0, t_end_h * 3600.0, dt=dt, out_every=out_every, newton_tol=1e-8, stop=stop,
                          max_wall_s=max_wall_s)
    t = rec['t']
    A = np.pi * (cfg.D_mm / 1000.0) ** 2 / 4.0
    dx = cfg.L_m / m.N
    vliq = A * dx * np.sum(1.0 - rec['alpha'], axis=1)
    series = dict(pwf=rec['p_wf_atma'], pwh=rec['p_wh_atma'], qin=rec['q_in_sm3day'],
                  qout=rec['q_out_liq_sm3day'], qgas=rec['q_out_gas_sm3day'], vliq=vliq)
    stats = dict(q=float(q), pres=float(m.cfg.p_res_atma), pwf_steady=float(d0['p_wf_atma']),
                 pwh_steady=float(d0['p_wh_atma']), lam_re=float(w[0].real), lam_im=float(abs(w[0].imag)),
                 nfail=int(rec.get('nfail', 0)), wall_stop=bool(rec.get('wall_stop', False)))
    stats.update(analyze(t, series, q, t_end_h * 3600.0, died=died['flag']))
    meta = dict(kw=kw, t_end_req_h=float(t_end_h), **stats)
    np.savez_compressed(out_path, t=t, x=rec['x_out'], alpha=rec['alpha'].astype(np.float32),
                        z=(np.arange(m.N) + 0.5) * cfg.L_m / m.N,
                        meta=np.array(json.dumps(meta, ensure_ascii=False)), **series)
    stats['path'] = str(out_path)
    return stats


def _run_job(args):
    kw, q, path, t_end_h, max_wall_s = (list(args) + [None])[:5]
    try:
        return run_point(kw, q, path, t_end_h=t_end_h, max_wall_s=max_wall_s)
    except Exception as e:
        return dict(q=float(q), status='numerics', err=repr(e), path=str(path))


def load_run(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files if k != 'meta'}
    out['meta'] = json.loads(str(d['meta']))
    return out


def reanalyze_run(path, t_end_h=None):
    """Recompute status and statistics of a saved run (e.g. after a change of the classification)."""
    d = load_run(path)
    meta = d.pop('meta')
    T = 3600.0 * (t_end_h or meta.get('t_end_req_h', 20.0))
    meta.update(analyze(d['t'], {k: d[k] for k in SERIES}, meta['q'], T, died=meta.get('status') == 'died'))
    np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **d)
    out = {k: v for k, v in meta.items() if k != 'kw'}
    out['path'] = str(path)
    return out
