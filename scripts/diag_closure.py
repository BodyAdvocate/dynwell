"""Диагностика изгиба VLP и второго окна неустойчивости при большом штуцере и без штуцера.

Для штуцера 20 мм и для варианта без штуцера (Pу = 10 атм) по сетке дебитов считается стационарное
решение, его собственные числа (медленные моды отдельно от быстрых), положение фронта, выше которого
замыкание Shi находится на ветви высоких скоростей (Fv|j| > v затопл.), и доля газа у устья.
Расчёт ведётся для исходного (резкого) замыкания и для сглаженного (closure_eps = 0.05).

  python scripts/diag_closure.py              # из кэша results/diag_closure.json, если он есть
  python scripts/diag_closure.py --recompute  # пересчитать (≈ 1-2 мин на 4 ядрах)
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import json
import argparse
import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

CASES = {'choke20': ('штуцер 20 мм', dict(d_choke_mm=20.0)),
         'nochoke': ('без штуцера, Pу = 10 атм', dict(outlet='pwh', p_wh_atma=10.0))}
EPS = (0.0, 0.05)
QS = [float(q) for q in np.arange(50.0, 170.1, 2.5)]
CACHE = os.path.join(ROOT, 'results', 'diag_closure.json')
FIG = os.path.join(ROOT, 'figures', 'diag_closure_transition.png')


def job(args):
    case, eps, q = args
    from dynwell.model import WellModel, WellConfig
    from dynwell import core as C
    from dynwell.study import LAM_FAST
    kw = dict(CASES[case][1])
    kw['closure_eps'] = eps
    m = WellModel(WellConfig().copy(**kw))
    try:
        y, r = m.steady_at_rate(q)
        w, J = m.eigen(y)
        slow = w[np.abs(w) < LAM_FAST]
        fast = w[np.abs(w) >= LAM_FAST]
        S = C.cell_states(y, m.par, m.Tc, m.pcache.copy())
        d = m.diagnostics(y)
        jc = 0.5 * (d['j'][:-1] + d['j'][1:])
        rg, rl, sg = S[:, 2], S[:, 3], S[:, 9]
        drho = np.maximum(rl - rg, 1.0)
        vc = (sg * C.G_ACC * drho / rl ** 2) ** 0.25
        NB = m.par[C.I_D] ** 2 * C.G_ACC * drho / sg
        Ku = np.sqrt(142.0 / np.sqrt(NB) * (np.sqrt(1.0 + NB / (142.0 ** 2 * 0.008)) - 1.0))
        ratio = m.par[C.I_FV] * np.abs(jc) / (Ku * np.sqrt(rl / rg) * vc)
        on = ratio > 1.0
        k = m.N
        while k > 0 and on[k - 1]:
            k -= 1
        depth = (m.N - k) * m.cfg.L_m / m.N
        return dict(case=case, eps=eps, q=q, pwf=float(d['p_wf_atma']),
                    re=float(slow[0].real) if slow.size else None, im=float(abs(slow[0].imag)) if slow.size else None,
                    re_all=float(w[0].real), fast_re=float(fast.real.max()) if fast.size else None,
                    alpha_top=float(S[-1, 1]), ratio_top=float(ratio[-1]), depth_front=float(depth))
    except Exception as e:
        return dict(case=case, eps=eps, q=q, err=repr(e))


def compute(jobs=4):
    items = [(c, e, q) for c in CASES for e in EPS for q in QS]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context('spawn')) as ex:
        out = list(ex.map(job, items, chunksize=2))
    json.dump(out, open(CACHE, 'w'), ensure_ascii=False, indent=1)
    return out


def plot(rows, path=FIG):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(15, 11), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1.25]))
    for col, case in enumerate(CASES):
        a1, a2, a3 = axs[:, col]
        R = {e: sorted([r for r in rows if r['case'] == case and r['eps'] == e and 'err' not in r], key=lambda r: r['q']) for e in EPS}
        sh = R[0.0]
        q = np.array([r['q'] for r in sh])
        dep = np.array([r['depth_front'] for r in sh])
        on = q[dep > 0]
        full = q[dep >= 2499.0]
        if on.size:
            q1 = on[0]
            q2 = full[0] if full.size else q[-1]
            for ax in (a1, a2, a3):
                ax.axvspan(q1, q2, color='0.85', alpha=0.6, lw=0, zorder=0)
            a1.annotate('фронт смены ветви\nидёт от устья к забою', ((q1 + q2) / 2, 0.97), xycoords=('data', 'axes fraction'),
                        ha='center', va='top', fontsize=8.5, color='0.3')
        a1.plot(q, [r['pwf'] for r in sh], '-', color='tab:blue', lw=2, label='резкое замыкание Shi (как в расчётах)')
        sm = R[0.05]
        a1.plot([r['q'] for r in sm], [r['pwf'] for r in sm], '--', color='tab:orange', lw=1.6, label='сглаженное (closure_eps = 0.05)')
        a1.set_ylabel('Pзаб (VLP), атм')
        a1.set_title(CASES[case][0], fontsize=11)
        a1.legend(fontsize=8.5, loc='lower left')
        a1.grid(alpha=0.3)
        a2.plot(q, dep, 'o-', color='tab:purple', ms=3.5, label='глубина фронта Fv|j| = v затопл. от устья')
        a2.set_ylabel('глубина фронта, м')
        a2.set_ylim(-80, 2600)
        b2 = a2.twinx()
        b2.plot(q, [r['alpha_top'] for r in sh], '-', color='tab:green', lw=1.4, label='доля газа в верхней ячейке')
        b2.plot(q, [r['ratio_top'] for r in sh], ':', color='tab:red', lw=1.4, label='Fv|j| / v затопл. у устья')
        b2.axhline(1.0, color='tab:red', lw=0.8, alpha=0.5)
        b2.set_ylabel('доля газа, отношение')
        h1, l1 = a2.get_legend_handles_labels()
        h2, l2 = b2.get_legend_handles_labels()
        a2.legend(h1 + h2, l1 + l2, fontsize=8, loc='center right')
        a2.grid(alpha=0.3)
        fa = [(r['q'], r['fast_re']) for r in sh if r.get('fast_re') is not None and r['fast_re'] > 0]
        if fa:
            a3.plot([x for x, _ in fa], [y for _, y in fa], 'x', color='0.35', ms=8, mew=1.6, label='быстрые моды, резкое замыкание (рост за секунды)')
        fs = [(r['q'], r['fast_re']) for r in sm if r.get('fast_re') is not None and r['fast_re'] > 0]
        if fs:
            a3.plot([x for x, _ in fs], [y for _, y in fs], '+', color='tab:orange', ms=8, mew=1.4, label='быстрые моды, сглаженное')
        a3.plot(q, [r['re'] for r in sh], 'o-', color='tab:blue', ms=4, label='медленная мода, резкое замыкание')
        a3.plot([r['q'] for r in sm], [r['re'] for r in sm], 's--', color='tab:orange', ms=3.5, label='медленная мода, сглаженное')
        a3.axhline(0, color='k', lw=0.9)
        a3.set_yscale('symlog', linthresh=1e-4)
        a3.set_ylabel('max Re λ, 1/с')
        a3.set_xlabel('дебит жидкости, ст. м³/сут')
        a3.legend(fontsize=7.5, loc='lower right')
        a3.grid(alpha=0.3)
    fig.suptitle('Изгиб VLP и второе окно неустойчивости: у устья скорость смеси достигает скорости затопления, '
                 'и замыкание Shi переходит на другую ветвь', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    rows = compute(a.jobs) if (a.recompute or not os.path.exists(CACHE)) else json.load(open(CACHE))
    print('figure:', os.path.relpath(plot(rows), ROOT))


if __name__ == '__main__':
    main()
