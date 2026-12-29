"""DynWell: расчёт серий VLP с зонами устойчивости, динамической VLP и графиков динамики в точке.

Примеры:
  python scripts/make_all.py --all                       # всё: серии, динамическая VLP, точки, графики
  python scripts/make_all.py --families gor wc --jobs 4  # только выбранные серии
  python scripts/make_all.py --dynvlp --t-end-h 20       # только динамическая VLP (переходные расчёты)
  python scripts/make_all.py --plots-only                # перестроить графики из results/
  python scripts/make_all.py --plots-only --reanalyze    # пересчитать статусы сохранённых расчётов и перестроить графики
  python scripts/make_all.py --dynvlp --dyn-q 12.5 14    # пересчитать отдельные точки динамической VLP (слияние с results/)
  python scripts/make_all.py --point gor "ГФ 100 м³/м³" 16
  python scripts/make_all.py --plots-only --diag --report  # графики, диагностика замыкания и отчёт без пересчёта
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import json
import re
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

RES = os.path.join(ROOT, 'results')
RUNS = os.path.join(RES, 'runs')
FIG = os.path.join(ROOT, 'figures')
DOCS = os.path.join(ROOT, 'docs')
DYN_Q = [12.5, 14, 16, 18, 20, 23, 27, 32, 40, 52, 70]
POINTS = [('gor', 'ГФ 100 м³/м³', 27.0), ('gor', 'ГФ 100 м³/м³', 16.0), ('gor', 'ГФ 100 м³/м³', 12.5),
          ('choke', 'без штуцера, Pу = 10 атм', 113.0)]
BASE_KW = {}


def pmap(fn, items, jobs):
    if jobs <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(max_workers=min(jobs, len(items)), mp_context=mp.get_context('spawn')) as ex:
        return list(ex.map(fn, items))


def compute_families(names, jobs):
    from dynwell import study
    items, owners = [], []
    for name in names:
        for case in study.FAMILIES[name]['cases']:
            items.append(case)
            owners.append(name)
    t0 = time.time()
    res = pmap(study._scan_job, items, jobs)
    for name in names:
        fam = study.FAMILIES[name]
        curves = [r for r, o in zip(res, owners) if o == name]
        json.dump(dict(name=name, title=fam['title'], base=fam['base'], curves=curves),
                  open(os.path.join(RES, f'family_{name}.json'), 'w'), ensure_ascii=False, indent=1)
    print(f'families {names}: {time.time() - t0:.0f} s', flush=True)


def compute_dynamic(q_list, jobs, t_end_h, tag='base', kw=None, max_wall_s=None):
    from dynwell import dynamics
    kw = BASE_KW if kw is None else kw
    items = [(kw, float(q), os.path.join(RUNS, f'{tag}_q{q:g}.npz'), t_end_h, max_wall_s) for q in q_list]
    t0 = time.time()
    runs = pmap(dynamics._run_job, items, jobs)
    prev = load_json(f'dynvlp_{tag}.json')
    if prev:                                   # merge with earlier runs (re-computed rates replace old ones)
        keep = {round(r['q'], 6): r for r in prev['runs']}
        for r in runs:
            keep[round(r['q'], 6)] = r
        runs = sorted(keep.values(), key=lambda r: r['q'])
    json.dump(dict(tag=tag, kw=kw, t_end_h=t_end_h, runs=runs), open(os.path.join(RES, f'dynvlp_{tag}.json'), 'w'),
              ensure_ascii=False, indent=1)
    print(f'dynamic VLP {tag}: {time.time() - t0:.0f} s', flush=True)
    return runs


def reanalyze_dynamic(tag='base'):
    """Пересчитать статусы и min / max / среднее сохранённых переходных расчётов без их повторного запуска."""
    from dynwell import dynamics
    dyn = load_json(f'dynvlp_{tag}.json')
    if not dyn:
        return
    runs = []
    for r in dyn['runs']:
        p = os.path.join(RUNS, f"{tag}_q{r['q']:g}.npz")
        if os.path.exists(p):
            rr = {k: r[k] for k in ('q', 'pres', 'pwf_steady', 'pwh_steady', 'lam_re', 'lam_im', 'nfail') if k in r}
            rr.update(dynamics.reanalyze_run(p, dyn['t_end_h']))
            runs.append(rr)
        else:
            runs.append(r)
    dyn['runs'] = runs
    json.dump(dyn, open(os.path.join(RES, f'dynvlp_{tag}.json'), 'w'), ensure_ascii=False, indent=1)


def load_json(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def short_label(label):
    parts = label.split()
    return re.sub(r'[^0-9A-Za-zА-Яа-яЁё]+', '', parts[0] + (parts[1] if len(parts) > 1 else ''))


def ensure_point_run(fam_name, label, q, t_end_h):
    from dynwell import study, dynamics
    kw = dict(next(k for l, k in study.FAMILIES[fam_name]['cases'] if l == label))
    base_like = all(kw.get(k) == v for k, v in dict(rsb_m3m3=100, rp_m3m3=100).items()) and len(kw) <= 2
    path = os.path.join(RUNS, (f'base_q{q:g}.npz' if base_like else f'{fam_name}_{short_label(label)}_q{q:g}.npz'))
    if not os.path.exists(path):
        dynamics.run_point(kw, q, path, t_end_h=t_end_h, max_wall_s=900.0)
    return path


def make_figures(t_end_h, extra_points=()):
    from dynwell import plots, study, dynamics
    made = []
    for name in study.FAMILIES:
        fam = load_json(f'family_{name}.json')
        if fam:
            p = os.path.join(FIG, f'vlp_family_{name}.png')
            plots.plot_family(fam, p)
            made.append(p)
    dyn = load_json('dynvlp_base.json')
    gor = load_json('family_gor.json')
    if dyn and gor:
        base_curve = next(c for c in gor['curves'] if c['label'] == 'ГФ 100 м³/м³')
        p = os.path.join(FIG, 'dynamic_vlp_base.png')
        plots.plot_dynamic_vlp(dyn, base_curve, p)
        made.append(p)
    for i, (fam_name, label, q) in enumerate(list(POINTS) + list(extra_points)):
        fam = load_json(f'family_{fam_name}.json')
        if not fam:
            continue
        path = ensure_point_run(fam_name, label, q, t_end_h)
        run = dynamics.load_run(path)
        p = os.path.join(FIG, f'point_{fam_name}_{short_label(label)}_q{q:g}.png')
        plots.plot_point(fam, label, run, p)
        made.append(p)
    return made


def write_docs():
    from dynwell import study
    parts = []
    for name in study.FAMILIES:
        fam = load_json(f'family_{name}.json')
        if fam:
            parts.append(f"### {fam['title']}\n\n" + study.summary_table(fam) + '\n')
    dyn = load_json('dynvlp_base.json')
    if dyn:
        rows = ['| q, ст. м³/сут | Pпл, атм | статус | Pзаб min / ср. / max, атм | жидкость через штуцер min / ср. / max | период, мин |',
                '|---|---|---|---|---|---|']
        from dynwell.dynamics import STATUS_RU
        for r in sorted(dyn['runs'], key=lambda r: r['q']):
            stt = STATUS_RU.get(r.get('status'), r.get('status'))
            if r.get('status') in ('numerics', 'dying'):
                stt += f" (расчёт остановлен на {r['t_end_h']:.1f} ч)"
            if 'pwf_min' in r:
                per = f"{r['period_min']:.0f}" if r.get('period_min') else ''
                rows.append(f"| {r['q']:g} | {r['pres']:.1f} | {stt} | {r['pwf_min']:.1f} / {r['pwf_mean']:.1f} / {r['pwf_max']:.1f} | "
                            f"{r['qout_min']:.1f} / {r['qout_mean']:.1f} / {r['qout_max']:.1f} | {per} |")
            else:
                rows.append(f"| {r['q']:g} | {r.get('pres', float('nan')):.1f} | {stt} | | | |")
        parts.append(f"### Динамическая VLP (базовый случай, {dyn['t_end_h']:g} ч расчёта, статистика за последнюю четверть расчёта, для остановленных расчётов за вторую половину рассчитанного интервала)\n\n" + '\n'.join(rows) + '\n')
    open(os.path.join(RES, 'summary.md'), 'w').write('\n'.join(parts))
    tpl = open(os.path.join(DOCS, 'FIGURES_template.md')).read()
    open(os.path.join(DOCS, 'FIGURES.md'), 'w').write(tpl.replace('{{TABLES}}', '\n'.join(parts)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--families', nargs='*')
    ap.add_argument('--dynvlp', action='store_true')
    ap.add_argument('--dyn-q', nargs='*', type=float, default=DYN_Q)
    ap.add_argument('--t-end-h', type=float, default=20.0)
    ap.add_argument('--point', nargs=3, action='append', metavar=('FAMILY', 'LABEL', 'Q'))
    ap.add_argument('--plots-only', action='store_true')
    ap.add_argument('--no-figures', action='store_true', help='только расчёт, без графиков')
    ap.add_argument('--report', action='store_true', help='собрать отчёт reports/DynWell_report.{md,docx,html}')
    ap.add_argument('--diag', action='store_true', help='диагностика смены ветви замыкания (scripts/diag_closure.py)')
    ap.add_argument('--reanalyze', action='store_true', help='пересчитать статусы сохранённых переходных расчётов')
    ap.add_argument('--max-wall-s', type=float, default=900.0, help='ограничение времени одного переходного расчёта, с')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    for d in (RES, RUNS, FIG):
        os.makedirs(d, exist_ok=True)
    from dynwell import study
    if not a.plots_only:
        fams = list(study.FAMILIES) if (a.all and a.families is None) else (a.families or [])
        if fams:
            compute_families(fams, a.jobs)
        if a.all or a.dynvlp:
            compute_dynamic(a.dyn_q, a.jobs, a.t_end_h, max_wall_s=a.max_wall_s)
    if a.reanalyze:
        reanalyze_dynamic()
    extra = [(f, l, float(q)) for f, l, q in (a.point or [])]
    if a.no_figures:
        return
    if a.all or a.diag:
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'diag_closure.py'), '--jobs', str(a.jobs)], check=False)
    made = make_figures(a.t_end_h, extra)
    write_docs()
    if a.all or a.report:
        from dynwell import report
        files, how = report.build(ROOT)
        made += files
    print('figures:', *[os.path.relpath(p, ROOT) for p in made], sep='\n  ')


if __name__ == '__main__':
    main()
