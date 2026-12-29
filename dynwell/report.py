"""Автосборка отчёта: картинки из figures/ и таблицы из results/ -> reports/DynWell_report.{md,docx,html}.

Любая новая картинка в figures/ попадает в отчёт сама. Известные типы графиков (серии VLP, динамическая
VLP, точки, диагностика) получают подписи и пояснения, остальные попадают в раздел «Прочие графики».
"""
import os
import re
import json
import glob
import base64
import shutil
import datetime
import subprocess
from . import study
from .dynamics import STATUS_RU

INTRO = ('Отчёт собран автоматически скриптом scripts/build_report.py (он же вызывается из '
         'scripts/make_all.py с ключами --report или --all). Картинки берутся из папки figures, таблицы из папки '
         'results. Новая картинка в figures попадает в отчёт сама: известные типы графиков получают подписи и '
         'пояснения, остальные собираются в раздел «Прочие графики».')

MODEL = ('Модель DynWell описывает нестационарное течение в вертикальной фонтанной скважине дрейфовой '
         '(drift-flux) моделью с тремя компонентами (нефть, вода, газ). Свойства флюидов рассчитываются по '
         'корреляциям Standing для black oil (как в unfpy), скольжение фаз по замыканию Shi et al. (2005), трение по '
         'Churchill. На забое задана линейная IPR, на устье штуцер типа Sachdeva с давлением в линии 10 атм. '
         'Базовый случай включает глубину 2500 м, НКТ 62 мм, газовый фактор 100 м³/м³, обводненность 0%, '
         'коэффициент продуктивности 1 ст.м³/(сут·атм), штуцер 10 мм и 100 расчётных ячеек. Устойчивость рабочих '
         'точек оценивается по собственным числам линеаризованной модели, поведение во времени проверяется '
         'переходными расчётами.')

TEXT = {
    'families': ('Для каждой точки VLP пластовое давление подбирается так, чтобы IPR проходила через эту точку, '
                 'что соответствует сценарию истощения пласта. Сплошная линия обозначает устойчивый режим, красная '
                 'подсветка показывает пульсации (колебательную неустойчивость), пунктир отмечает статически '
                 'неустойчивую ветвь левее точки касания IPR и VLP. Оранжевая подсветка отмечает апериодическую '
                 'неустойчивость правее статического предела, серые крестики показывают быстрые численные моды, '
                 'ромб отмечает дебит, при котором у устья скорость смеси достигает скорости затопления в замыкании '
                 'Shi. Треугольник вершиной вниз отмечает минимум VLP, белый треугольник статический предел, красный '
                 'кружок границу пульсаций.'),
    'dynamic': ('Для каждого заданного дебита выполняется 20 ч переходного расчёта с малым начальным возмущением '
                'по ведущей собственной форме. По последней четверти расчёта берутся минимум, максимум и среднее '
                'забойного давления и дебита жидкости через штуцер. Крестом отмечены режимы, на которых скважина '
                'глохнет, то есть вынос жидкости прекращается, приток падает и забойное давление растёт к пластовому.'),
    'points': ('Слева показана серия VLP с выбранной точкой, IPR через неё и следом колебаний вдоль IPR. Справа во '
               'времени показаны забойное, пластовое и устьевое давления, приток из пласта и расход жидкости и газа '
               'через штуцер, объём жидкости в НКТ и доля жидкости у устья, а также карта доли жидкости по глубине.'),
    'diag': ('При штуцере 20 мм и без штуцера на VLP около 100 м³/сут виден изгиб, а за первым окном пульсаций '
             'появляется второе. Причина в замыкании дрейфа Shi. Параметр распределения C0 зависит от '
             'β = max(α, Fv·α·|j|/vзатопл). Пока скорость смеси у устья меньше скорости затопления (около '
             '3.2…3.4 м/с), β = α. Когда она достигает этой скорости (примерно при 99 м³/сут без штуцера и 104 м³/сут '
             'при штуцере 20 мм), замыкание переходит на ветвь высоких скоростей. C0 в верхней части НКТ уменьшается к '
             'единице, доля газа там скачком растёт примерно с 0.76 до 0.84, столб становится легче, и VLP резко '
             'идёт вниз. С ростом дебита зона этой ветви опускается от устья к забою примерно на 25 м на каждый '
             'м³/сут и к 143 м³/сут занимает всю НКТ, поэтому VLP на этом участке снижается круче, а её минимум '
             'сдвигается к 150…170 м³/сут.\n\n'
             'Устойчивость на этом участке складывается из двух эффектов. В точках, где фронт смены ветви проходит '
             'через ячейку с изломом замыкания, линейный анализ даёт быстрые моды с ростом за секунды. Они сильно '
             'меняются при переходе от 100 к 200 ячейкам и при сглаживании замыкания, то есть являются численным '
             'артефактом, и на графиках показаны серыми крестиками. Кроме них есть медленная мода с периодом около '
             '55 мин. Она неустойчива примерно от 106 до 119 м³/сут при штуцере 20 мм и от 99 до 133 м³/сут без '
             'штуцера и почти не зависит от сетки и сглаживания. Переходный расчёт без штуцера при 113 м³/сут '
             'показывает сильные пульсации. Механизм связан с подвижным фронтом смены режима, поскольку небольшое '
             'изменение дебита сдвигает фронт на десятки метров и заметно меняет гидростатику столба. Между окнами '
             'медленная мода затухает, поэтому участок от 50 до 100 м³/сут действительно устойчив. Насколько второе '
             'окно отражает реальную физику, зависит от того, насколько резко в действительности происходит переход '
             'к высокоскоростному режиму. В замыкании Shi он резкий, поэтому результат стоит проверить другим '
             'замыканием и сравнением с OLGA.'),
}

SECTIONS = [('families', 'Серии VLP с зонами устойчивости', r'^vlp_family_'),
            ('dynamic', 'Динамическая VLP', r'^dynamic_vlp'),
            ('points', 'Динамика в выбранных точках', r'^point_'),
            ('diag', 'Диагностика: изгиб VLP и второе окно при большом штуцере', r'^diag_')]
FAMILY_ORDER = ['gor', 'wc', 'choke', 'tubing']


def _json(root, name):
    p = os.path.join(root, 'results', name)
    return json.load(open(p)) if os.path.exists(p) else None


def md_rows(md):
    lines = [l for l in md.strip().splitlines() if l.startswith('|')]
    cells = [[c.strip() for c in l.strip('|').split('|')] for l in lines]
    return cells[0], [c for c in cells[2:]]


def dyn_rows(dyn):
    head = ['q, ст. м³/сут', 'Pпл, атм', 'статус', 'Pзаб min / ср. / max, атм', 'жидкость через штуцер min / ср. / max', 'период, мин']
    rows = []
    for r in sorted(dyn['runs'], key=lambda r: r['q']):
        st = STATUS_RU.get(r.get('status'), r.get('status'))
        if r.get('status') in ('numerics', 'dying'):
            st += f" (расчёт остановлен на {r['t_end_h']:.1f} ч)"
        if 'pwf_min' in r:
            rows.append([f"{r['q']:g}", f"{r['pres']:.1f}", st, f"{r['pwf_min']:.1f} / {r['pwf_mean']:.1f} / {r['pwf_max']:.1f}",
                         f"{r['qout_min']:.1f} / {r['qout_mean']:.1f} / {r['qout_max']:.1f}", f"{r['period_min']:.0f}" if r.get('period_min') else ''])
        else:
            rows.append([f"{r['q']:g}", f"{r.get('pres', float('nan')):.1f}", st, '', '', ''])
    return head, rows


def _short(label):
    parts = label.split()
    return re.sub(r'[^0-9A-Za-zА-Яа-яЁё]+', '', parts[0] + (parts[1] if len(parts) > 1 else ''))


def caption(root, fname):
    stem = os.path.splitext(fname)[0]
    m = re.match(r'^vlp_family_(\w+)$', stem)
    if m:
        fam = _json(root, f'family_{m.group(1)}.json')
        return fam['title'] if fam else stem
    if stem.startswith('dynamic_vlp'):
        return 'Динамическая VLP базового случая: min, max и среднее Pзаб и дебита по переходным расчётам'
    m = re.match(r'^point_(\w+?)_(.+)_q([0-9.]+)$', stem)
    if m:
        fam_name, short, q = m.group(1), m.group(2), float(m.group(3))
        fam = study.FAMILIES.get(fam_name)
        label = next((l for l, k in fam['cases'] if _short(l) == short), short) if fam else short
        runs = glob.glob(os.path.join(root, 'results', 'runs', f'*_q{q:g}.npz'))
        status = ''
        cand = [p for p in runs if os.path.basename(p).startswith(('base_' if fam_name == 'gor' and '100' in short else f'{fam_name}_{short}'))]
        if cand:
            import numpy as np
            meta = json.loads(str(np.load(cand[0])['meta']))
            status = STATUS_RU.get(meta.get('status'), meta.get('status', ''))
        return f'{label}, q = {q:g} ст. м³/сут' + (f': {status}' if status else '')
    if stem.startswith('diag_closure'):
        return 'Изгиб VLP и второе окно неустойчивости при штуцере 20 мм и без штуцера: смена ветви замыкания Shi у устья'
    return stem.replace('_', ' ')


def collect(root):
    figs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, 'figures', '*.png')))
    out, used = [], set()
    for key, title, pat in SECTIONS:
        sel = [f for f in figs if re.match(pat, f)]
        if key == 'families':
            sel.sort(key=lambda f: next((i for i, n in enumerate(FAMILY_ORDER) if f == f'vlp_family_{n}.png'), 99))
        if key == 'points':
            def _pk(f):
                m = re.match(r'^point_(\w+?)_.+_q([0-9.]+)\.png$', f)
                return (FAMILY_ORDER.index(m.group(1)) if m and m.group(1) in FAMILY_ORDER else 99, -float(m.group(2)) if m else 0)
            sel.sort(key=_pk)
        used.update(sel)
        if sel:
            out.append((key, title, sel))
    rest = [f for f in figs if f not in used]
    if rest:
        out.append(('other', 'Прочие графики', rest))
    return out


def tables_for(root, key):
    t = []
    if key == 'families':
        for n in FAMILY_ORDER:
            fam = _json(root, f'family_{n}.json')
            if fam:
                t.append((fam['title'], *md_rows(study.summary_table(fam))))
    if key == 'dynamic':
        dyn = _json(root, 'dynvlp_base.json')
        if dyn:
            t.append(('Динамическая VLP базового случая', *dyn_rows(dyn)))
    return t


def _md_table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(r) + ' |' for r in rows])


def build_markdown(root, sections):
    date = datetime.date.today().strftime('%d.%m.%Y')
    md = [f'# DynWell: устойчивость фонтанной скважины в левой зоне VLP\n', f'*Сборка {date}*\n', INTRO + '\n',
          '## Модель\n', MODEL + '\n']
    n = 0
    for key, title, figs in sections:
        md.append(f'## {title}\n')
        if key in TEXT:
            md.append(TEXT[key] + '\n')
        for f in figs:
            n += 1
            md.append(f'![{caption(root, f)}](../figures/{f})\n')
            md.append(f'*Рисунок {n}. {caption(root, f)}*\n')
        for t, head, rows in tables_for(root, key):
            md.append(f'**{t}**\n')
            md.append(_md_table(head, rows) + '\n')
    return '\n'.join(md)


def build_docx(root, sections, path):
    from docx import Document
    from docx.shared import Cm, Pt
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(12)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    doc.add_heading('DynWell: устойчивость фонтанной скважины в левой зоне VLP', 0)
    doc.add_paragraph(f"Сборка {datetime.date.today().strftime('%d.%m.%Y')}").italic = True
    doc.add_paragraph(INTRO)
    doc.add_heading('Модель', 1)
    doc.add_paragraph(MODEL)
    n = 0
    for key, title, figs in sections:
        doc.add_heading(title, 1)
        for par in TEXT.get(key, '').split('\n\n'):
            if par.strip():
                doc.add_paragraph(par.strip())
        for f in figs:
            n += 1
            doc.add_picture(os.path.join(root, 'figures', f), width=Cm(17.0))
            doc.add_paragraph(f'Рисунок {n}. {caption(root, f)}', style='Caption')
        for t, head, rows in tables_for(root, key):
            doc.add_paragraph(t, style='Caption')
            tb = doc.add_table(rows=1, cols=len(head))
            tb.style = 'Table Grid'
            for i, h in enumerate(head):
                tb.rows[0].cells[i].text = h
            for r in rows:
                cells = tb.add_row().cells
                for i, v in enumerate(r):
                    cells[i].text = v
            for row in tb.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(9)
    doc.save(path)


def build_html(md_path, html_path):
    rep = os.path.dirname(md_path)
    if shutil.which('pandoc'):
        for flag in ('--embed-resources', '--self-contained'):
            r = subprocess.run(['pandoc', os.path.basename(md_path), '-s', flag, '--metadata', 'title=DynWell',
                                '-o', os.path.basename(html_path)], cwd=rep, capture_output=True, text=True)
            if r.returncode == 0:
                return 'pandoc'
    md = open(md_path, encoding='utf-8').read()
    def img(m):
        p = os.path.normpath(os.path.join(rep, m.group(2)))
        b = base64.b64encode(open(p, 'rb').read()).decode()
        return f'<p><img alt="{m.group(1)}" src="data:image/png;base64,{b}" style="max-width:100%"></p>'
    body = re.sub(r'!\[(.*?)\]\((.*?)\)', img, md)
    body = re.sub(r'^### (.*)$', r'<h3>\1</h3>', body, flags=re.M)
    body = re.sub(r'^## (.*)$', r'<h2>\1</h2>', body, flags=re.M)
    body = re.sub(r'^# (.*)$', r'<h1>\1</h1>', body, flags=re.M)
    open(html_path, 'w', encoding='utf-8').write('<html><meta charset="utf-8"><body style="font-family:sans-serif;max-width:1100px;margin:auto">'
                                                 + body.replace('\n\n', '<br><br>') + '</body></html>')
    return 'fallback'


def build(root):
    rep = os.path.join(root, 'reports')
    os.makedirs(rep, exist_ok=True)
    sections = collect(root)
    md_path = os.path.join(rep, 'DynWell_report.md')
    open(md_path, 'w', encoding='utf-8').write(build_markdown(root, sections))
    out = [md_path]
    try:
        build_docx(root, sections, os.path.join(rep, 'DynWell_report.docx'))
        out.append(os.path.join(rep, 'DynWell_report.docx'))
    except ImportError:
        print('python-docx не установлен, DOCX пропущен (pip install python-docx)')
    how = build_html(md_path, os.path.join(rep, 'DynWell_report.html'))
    out.append(os.path.join(rep, 'DynWell_report.html'))
    return out, how
