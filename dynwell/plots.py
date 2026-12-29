"""Figures: VLP families with stability zones, dynamic VLP (min/max/mean), dynamics at a point."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .study import classify
from .dynamics import STATUS_RU

NOTE = ('Устойчивость: собственные числа\nлинеаризованной drift-flux модели.\n'
        'Pпл для каждой точки подобрано так,\nчто IPR проходит через VLP\n(PI = 1 ст.м³/(сут·атм)).\n'
        'H = 2500 м, Pлин = 10 атм')


def style_handles():
    return [Line2D([], [], color='gray', lw=2.2, label='устойчиво'),
            Line2D([], [], color='red', lw=8, alpha=0.35, label='пульсации (колебательная неустойчивость)'),
            Line2D([], [], color='gray', ls=':', lw=1.6, label='статически неустойчиво (левее касания IPR)'),
            Line2D([], [], marker='o', color='red', mec='k', ls='', ms=8, label='граница пульсаций (Хопф)'),
            Line2D([], [], marker='^', color='white', mec='k', ls='', ms=8, label='статический предел (касание IPR)'),
            Line2D([], [], marker='v', color='gray', mec='k', ls='', ms=8, label='минимум VLP')]


EXTRA_HANDLES = {
    'aper': Line2D([], [], color='darkorange', lw=8, alpha=0.35, label='неустойчиво апериодически (не статический предел)'),
    'fast': Line2D([], [], marker='x', color='0.35', ls='', ms=7, label='быстрая численная мода (артефакт замыкания)'),
    'flood': Line2D([], [], marker='D', color='white', mec='k', ls='', ms=7, label='у устья j = v затопл. (смена ветви замыкания Shi)'),
}


def curve_features(c):
    qs, pwf, st, hopf, q_st = classify(c)
    f = set()
    if np.any(st == 'aper'):
        f.add('aper')
    if any((p.get('fast_re') or -1) > 0 for p in c.get('pts', [])):
        f.add('fast')
    if c.get('q_flood') and c['q_flood'] <= qs[-1]:
        f.add('flood')
    return f


def draw_curve(ax, c, col, lw=2.2, label=None, show_ipr=False):
    qs, pwf, st, hopf, q_st = classify(c)
    for zone in ('stable', 'osc', 'aper', 'static', 'unknown'):
        m = st == zone
        if not m.any():
            continue
        mm = m.copy()
        if zone != 'stable':
            mm[1:] |= m[:-1]
            mm[:-1] |= m[1:]
        y = np.where(mm, pwf, np.nan)
        if zone == 'osc':
            ax.plot(qs, y, color='red', lw=9, alpha=0.22, solid_capstyle='round', zorder=1)
        if zone == 'aper':
            ax.plot(qs, y, color='darkorange', lw=9, alpha=0.3, solid_capstyle='round', zorder=1)
        ax.plot(qs, y, color=col, lw=(1.6 if zone == 'static' else lw),
                ls={'static': ':', 'unknown': '--'}.get(zone, '-'), zorder=2)
    for p in c.get('pts', []):
        if (p.get('fast_re') or -1) > 0:
            ax.plot(p['q'], np.interp(p['q'], qs, pwf), 'x', color='0.35', ms=7, mew=1.5, zorder=6)
    if c.get('q_flood') and c['q_flood'] <= qs[-1]:
        ax.plot(c['q_flood'], np.interp(c['q_flood'], qs, pwf), 'D', mfc='white', mec=col, mew=1.6, ms=7, zorder=5)
    if label:
        ax.plot([], [], color=col, lw=lw, label=label)
    ax.plot(c['q_min'], np.interp(c['q_min'], qs, pwf), 'v', color=col, mec='k', ms=8, zorder=4)
    if q_st is not None:
        ax.plot(q_st, np.interp(q_st, qs, pwf), '^', color='white', mec='k', ms=8, zorder=4)
    for qz, per in hopf:
        if np.isfinite(per):
            p = np.interp(qz, qs, pwf)
            ax.plot(qz, p, 'o', color='red', mec='k', ms=8, zorder=5)
            if show_ipr:
                pi = c.get('pi', 1.0)
                pres = p + qz / pi
                ax.plot([0, pres * pi], [pres, 0], color=col, lw=0.9, ls='--', alpha=0.7, zorder=1)
    return qs, pwf


def draw_family(ax, fam, show_ipr=False):
    curves = [c for c in fam['curves'] if 'err' not in c]
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(curves)))
    xmax, lo, hi = 150.0, np.inf, -np.inf
    for c, col in zip(curves, cols):
        qs, pwf = draw_curve(ax, c, col, label=c['label'], show_ipr=show_ipr)
        xmax = max(xmax, min(1.6 * c['q_min'], qs[-1]))
    for c in curves:
        qs, pwf = np.asarray(c['qs']), np.asarray(c['pwf'])
        sel = qs <= xmax
        lo, hi = min(lo, pwf[sel].min()), max(hi, pwf[sel].max())
    ax.set_xlim(0, xmax)
    ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ax.set_xlabel('дебит жидкости, ст. м³/сут')
    ax.set_ylabel('забойное давление, атм')
    ax.grid(alpha=0.3)
    return xmax


def plot_family(fam, path, show_ipr=False):
    fig, ax = plt.subplots(figsize=(13, 6.8))
    draw_family(ax, fam, show_ipr=show_ipr)
    leg = ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, title='VLP')
    ax.add_artist(leg)
    feats = set().union(*[curve_features(c) for c in fam['curves'] if 'err' not in c])
    ax.legend(handles=style_handles() + [EXTRA_HANDLES[k] for k in ('aper', 'fast', 'flood') if k in feats],
              loc='upper left', bbox_to_anchor=(1.01, 0.56), fontsize=8.5)
    ax.text(1.01, 0.0, NOTE, transform=ax.transAxes, ha='left', va='bottom', fontsize=8,
            bbox=dict(fc='white', ec='0.7', alpha=0.9))
    ax.set_title(fam['title'], fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_dynamic_vlp(dyn, base_curve, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 9.4), sharex=True, gridspec_kw=dict(height_ratios=[1.7, 1.0]))
    runs = sorted(dyn['runs'], key=lambda r: r['q'])
    xmax = max(r['q'] for r in runs) * 1.15
    qs, pwf = draw_curve(a1, base_curve, '0.45', lw=1.8, label='стационарная VLP, зоны по линейному анализу')
    ok = [r for r in runs if 'pwf_min' in r]
    ylo, yhi = pwf[qs <= xmax].min(), pwf[qs <= xmax].max()
    if ok:
        x = np.array([r['q'] for r in ok])
        g = lambda k: np.array([r[k] for r in ok])
        a1.fill_between(x, g('pwf_min'), g('pwf_max'), color='orange', alpha=0.18, lw=0)
        a1.plot(x, g('pwf_min'), 'o-', color='tab:blue', label='min (переходный расчёт)')
        a1.plot(x, g('pwf_max'), 'o-', color='tab:orange', label='max')
        a1.plot(x, g('pwf_mean'), 'o-', color='0.35', label='среднее')
        ylo, yhi = min(ylo, g('pwf_min').min()), max(yhi, g('pwf_max').max())
        a2.fill_between(x, g('qout_min'), g('qout_max'), color='orange', alpha=0.18, lw=0)
        a2.plot(x, g('qout_min'), 'o-', color='tab:blue', label='min, жидкость через штуцер')
        a2.plot(x, g('qout_max'), 'o-', color='tab:orange', label='max')
        a2.plot(x, g('qout_mean'), 'o-', color='0.35', label='среднее')
        a2.plot(x, g('qin_mean'), 's--', color='tab:green', ms=5, label='среднее поступление из пласта')
        for r in ok:
            if r.get('period_min'):
                a1.annotate(f"T ≈ {r['period_min']:.0f} мин", (r['q'], r['pwf_max']), textcoords='offset points',
                            xytext=(8, 6), ha='left', fontsize=8, color='tab:red')
    for r in runs:
        if r.get('status') in ('died', 'dying'):
            a1.plot(r['q'], r.get('pwf_end', r['pwf_steady']), 'X', color='k', ms=11, zorder=6)
    stopped = [r for r in runs if r.get('status') in ('numerics', 'dying')]
    if stopped:
        txt = ('расчёт остановлен в фазе прекращения выноса жидкости:\n' +
               ', '.join(f"q = {r['q']:g} на {r['t_end_h']:.1f} ч" for r in stopped) +
               '\nmin / max для них по второй половине рассчитанного интервала')
        a1.text(0.30, 0.96, txt, transform=a1.transAxes, ha='left', va='top', fontsize=8, color='0.25',
                bbox=dict(fc='white', ec='0.8', alpha=0.9))
    a2.plot([0, xmax], [0, xmax], ':', color='0.6', lw=1, label='q = заданному')
    h = a1.get_legend_handles_labels()[0] + style_handles()[1:3] + style_handles()[3:5] + \
        [Line2D([], [], marker='X', color='k', ls='', ms=10, label='скважина глохнет (Pзаб на момент остановки расчёта)')]
    a1.legend(handles=h, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    a2.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    a1.set_xlim(0, xmax)
    a1.set_ylim(ylo - 4, yhi + 6)
    a1.set_ylabel('забойное давление, атм')
    a2.set_ylabel('дебит жидкости, ст. м³/сут')
    a2.set_xlabel('заданный дебит (стационарная рабочая точка), ст. м³/сут')
    a1.grid(alpha=0.3)
    a2.grid(alpha=0.3)
    a1.set_title(f"Динамическая VLP: min / max / среднее за последние {0.25 * dyn['t_end_h']:.0f} ч из {dyn['t_end_h']:.0f} ч "
                 f"(ГФ 100, обв. 0%, НКТ 62 мм, штуцер 10 мм, PI = 1)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _twin_legend(ax, axb, loc='upper right'):
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc=loc, fontsize=8, framealpha=0.85)


def plot_point(fam, curve_label, run, path):
    meta = run['meta']
    q, pres = meta['q'], meta['pres']
    curve = next(c for c in fam['curves'] if c['label'] == curve_label)
    pi = curve.get('pi', 1.0)
    t = run['t']
    th = t / 3600.0
    fig = plt.figure(figsize=(18, 10.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.35], height_ratios=[1, 1, 1, 1.3], hspace=0.1, wspace=0.3)
    axL = fig.add_subplot(gs[:, 0])
    xmax = draw_family(axL, fam)
    axL.plot(q, meta['pwf_steady'], '*', ms=22, color='gold', mec='k', zorder=8, label='выбранная точка')
    qq = np.array([0.0, min(pres * pi, xmax)])
    axL.plot(qq, pres - qq / pi, 'k--', lw=1.3, zorder=3, label=f'IPR: Pпл = {pres:.1f} атм, PI = {pi:g}')
    sel = t >= 0.5 * t[-1]
    if np.ptp(run['pwf'][sel]) > 0.2:
        axL.plot(run['qin'][sel], run['pwf'][sel], color='darkorange', lw=6, alpha=0.65, zorder=7,
                 label='размах колебаний вдоль IPR (2-я половина расчёта)')
    h = axL.get_legend_handles_labels()
    axL.legend(h[0], h[1], loc='upper center', bbox_to_anchor=(0.5, -0.075), ncol=2, fontsize=8.5, framealpha=0.9)
    axL.set_title(fam['title'], fontsize=10)
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 1], sharex=ax1)
    ax4 = fig.add_subplot(gs[3, 1], sharex=ax1)
    ax1.plot(th, run['pwf'], color='tab:blue', label='Pзаб')
    ax1.axhline(pres, color='k', ls='--', lw=1, label='Pпл')
    ax1.set_ylabel('Pзаб, атм')
    b1 = ax1.twinx()
    b1.plot(th, run['pwh'], color='tab:red', lw=1.2, label='Pу перед штуцером')
    b1.set_ylabel('Pу, атм')
    _twin_legend(ax1, b1)
    ax2.plot(th, run['qin'], color='tab:green', label='приток из пласта')
    ax2.plot(th, run['qout'], color='tab:blue', lw=1.2, label='жидкость через штуцер')
    ax2.set_ylabel('жидкость, ст. м³/сут')
    b2 = ax2.twinx()
    b2.plot(th, run['qgas'] / 1000.0, color='tab:orange', lw=1, label='газ через штуцер')
    b2.set_ylabel('газ, тыс. ст. м³/сут')
    _twin_legend(ax2, b2)
    ax3.plot(th, run['vliq'], color='tab:purple', label='объём жидкости в НКТ')
    ax3.set_ylabel('V жидкости, м³')
    b3 = ax3.twinx()
    b3.plot(th, 1.0 - run['alpha'][:, -1], color='tab:brown', lw=1, label='доля жидкости у устья')
    b3.set_ylabel('доля жидкости')
    _twin_legend(ax3, b3)
    z = run['z']
    L = z[-1] + 0.5 * (z[1] - z[0])
    pc = ax4.pcolormesh(th, L - z, (1.0 - run['alpha']).T, shading='auto', cmap='Blues', vmin=0, vmax=1)
    ax4.set_ylim(L, 0)
    ax4.set_ylabel('глубина, м')
    ax4.set_xlabel('время, ч')
    cax = ax4.inset_axes([1.01, 0.0, 0.015, 1.0])
    fig.colorbar(pc, cax=cax, label='доля жидкости')
    for ax in (ax1, ax2, ax3):
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.grid(alpha=0.3)
    ax4.set_xlim(0, th[-1])
    st = meta['status']
    line2 = STATUS_RU.get(st, st)
    if meta.get('period_min'):
        line2 += f", период ≈ {meta['period_min']:.0f} мин"
    if st in ('numerics', 'dying') or meta.get('t_end_h', 0) < 0.98 * meta.get('t_end_req_h', meta.get('t_end_h', 0)):
        line2 += f" (расчёт остановлен на {meta['t_end_h']:.1f} ч)"
    ax1.set_title(f"{curve_label}, q = {q:g} ст. м³/сут, Pпл = {pres:.1f} атм\n{line2}", fontsize=10.5)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
