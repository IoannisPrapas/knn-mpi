"""Generate SVG figures, CSV tables and offline HTML using Python 3.9+."""
import csv
import math
from html import escape
from pathlib import Path
from statistics import mean, median, stdev

root = Path(__file__).resolve().parents[1]
plots, tables = root / 'plots', root / 'tables'
for folder in (plots, tables):
    folder.mkdir(exist_ok=True)


def read(name):
    result = {}
    with (root / name).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = row['job'], row['step']
            if key in result:
                raise ValueError(f'{name}: duplicate {key}')
            result[key] = row
    return result


def positive(text):
    x = float(text)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(text)
    return x


def mib(text):
    return positive(text[:-1]) * {'K': 1/1024, 'M': 1, 'G': 1024}[text[-1]]


def table(name, header, rows):
    with (tables / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


# Keep diagnostic runs out of application averages and scaling curves.
all_runs = read('times.csv')
times = {k:r for k,r in all_runs.items() if r['mode']=='standard'}
benchmark_jobs = {job for job,step in all_runs.keys() - times.keys()}
memory = {k:r for k,r in read('memory.csv').items() if k[0] not in benchmark_jobs or k in times}
overlap = {}
for (job,step),r in all_runs.items():
    if r['mode']=='standard':
        continue
    positive(r['total'])
    for s,mode,seconds in [(step,r['mode'],r['ring_s']), (r['comm_step'],'comm',r['comm_s'])]:
        if not s:
            continue
        positive(seconds)
        if (job,s) in overlap:
            raise ValueError(f'Duplicate ring step {job}.{s}')
        overlap[job,s] = dict(job=job,step=s,mode=mode,p=r['p'],thread=r['thread'],seconds=seconds)
if overlap != read('overlap.csv'):
    raise ValueError('Ring timings disagree with overlap.csv')
if times.keys() != memory.keys():
    raise ValueError(f'Unmatched memory keys: {times.keys() ^ memory.keys()}')

# Early MNIST jobs used default accounting. Keep their times and raw RSS.
early = {'2827641', '2827917', '2827981'}
joined = []
for key, row in times.items():
    row['rss'] = mib(memory[key]['maxrss'])
    row['total'] = positive(row['total'])
    joined.append([*key, *(row[k] for k in ('data','part','p','thread','total','rss')),
                   mib(memory[key]['averss']), int(key[0] not in early)])
table('runs','job step data part p thread total maxrss_MiB averss_MiB use_rss',joined)


def samples(data, part, p=64, thread=1, metric='total'):
    return [r[metric] for r in times.values() if
            (r['data'],int(r['part']),int(r['p']),int(r['thread'])) == (data,part,p,thread)
            and (metric != 'rss' or r['job'] not in early)]


colors = ['#2454aa','#008374','#b94b26','#64748b']
figures = []


def chart(name, title, note, groups, series, decimals=2):
    """Horizontal bars, zero origin, shared scale within each figure."""
    palette = colors[1:] if series == ["Part 2","Part 3"] else colors
    limit = max(v for _, values in groups for v in values if v is not None)
    height = 114 + sum(36*len(vals)+22 for _,vals in groups)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" '
           f'width="900" height="{height}" font-family="DejaVu Sans, sans-serif" fill="#16293e">',
           '<rect width="100%" height="100%" fill="white"/>']

    def label(x,y,text,size=15,bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{escape(str(text))}</text>')

    label(22,33,title,23,700)
    label(22,60,note,14)
    for i, item in enumerate(series):
        x = 22+210*i
        svg.append(f'<rect x="{x}" y="80" width="13" height="13" fill="{palette[i]}"/>')
        label(x+20,92,item,14,600)
    y = 114
    for group, values in groups:
        label(22,y+17,group,15,600)
        for i,v in enumerate(values):
            if v is None:
                label(182,y+17,'—')
            else:
                width = 574*v/limit
                svg.append(f'<rect x="182" y="{y}" width="{width:.3f}" height="22" rx="3" fill="{palette[i]}"/>')
                label(192+width,y+17,f'{v:.{decimals}f}',15,600)
            y += 36
        y += 22
    svg.append('</svg>')
    doc = ''.join(svg)
    (plots / (name + '.svg')).write_text(doc,encoding='utf-8')
    figures.append(doc)


parts = [1,2,3]
series = ['Part 1','Part 2','Part 3']
datasets = ['mnist','sift1m','gist1m','personal']
summary, ratios = [], []
for d in datasets:
    values = [samples(d,i) for i in parts]
    means = [mean(v) if v else None for v in values]
    best = min(x for x in means if x is not None)
    ratios.append((d.upper(),[x/best if x else None for x in means]))
    for i,v in zip(parts,values):
        if v:
            summary.append([d,i,len(v),mean(v),min(v),max(v)])
table('timings','data part runs mean_s min_s max_s',summary)
chart('01_relative','Runtime relative to the fastest mean for each dataset',
      '64 ranks, progress on. Lower is faster. A dash indicates a configuration outside the assignment.',ratios,series)

scale = []
for p in (8,16,32,64):
    for i in parts:
        v = samples('personal',i,p)
        speed = mean(samples('personal',i,8))/mean(v)
        scale.append([p,i,len(v),mean(v),speed,800*speed/p])
table('scaling','p part runs mean_s speedup efficiency_pct',scale)
for col,name,title in [(3,'02_scaling','Strong scaling · mean runtime (s)'),
                       (4,'03_speedup','Speedup relative to 8 ranks (×)'),
                       (5,'04_efficiency','Relative parallel efficiency (%)')]:
    groups = []
    for p in (8,16,32,64):
        v = [row[col] for row in scale if row[0]==p]
        if col > 3:
            v.append(p/8 if col==4 else 100)
        groups.append((f'{p} ranks',v))
    chart(name,title,'Personal dataset, progress on. Five runs for Part 3 at 64 ranks, one run for every other point.',
          groups,series+(['Ideal'] if col>3 else []))

memrows, groups = [], []
for d in ('mnist','sift1m','personal'):
    a,b = [samples(d,i,metric='rss') for i in (2,3)]
    memrows.append([d,len(a),mean(a),len(b),mean(b),100*(1-mean(b)/mean(a))])
    groups.append((d.upper(),[mean(a),mean(b)]))
table('memory','data n2 part2_MiB n3 part3_MiB reduction_pct',memrows)
chart('05_memory','Mean of per-run MaxRSS values (MiB)',
      '64 ranks, 1 s sampling requested. Personal Part 3 has five runs. All other bars have one.',
      groups,['Part 2','Part 3'])

configs = [(64,1),(64,0),(128,0)]
def config(p,t):
    return f"{p} / {'ON' if t else 'OFF'}"

progress = [(config(p,t),[mean(samples('personal',1,p,t))]) for p,t in configs]
chart('06_progress','Part 1 · full runtime (s)','Personal dataset, 128 allocated CPUs. One standard run per configuration.',progress,['Ranks / progress'],3)
table('progress','p thread total_s',[[p,t,v[0]] for (p,t),(_,v) in zip(configs,progress)])

overrows, groups = [], []
for p,t in configs:
    subset = [r for r in overlap.values() if (int(r['p']),int(r['thread']))==(p,t)]
    if len(subset)!=3 or len({r['job'] for r in subset})!=1:
        raise ValueError('Expected one matched triple per configuration')
    data = {r['mode']:positive(r['seconds']) for r in subset}
    c,m,b = (data[k] for k in ('compute','comm','combined'))
    raw = 100*(c+m-b)/m
    overrows.append([subset[0]['job'],p,t,c,m,b,b-c,raw,'in_range' if 0<=raw<=100 else 'out_of_range'])
    groups.append((config(p,t),[c,m,b]))
table('overlap_summary','job p thread compute_s comm_s combined_s combined_minus_compute_s raw_pct status',overrows)
chart('07_overlap','Part 1 · ring benchmark (s)',
      'Separate steps on cn47. The 64 ON estimate exceeds 100% and cannot quantify the hidden fraction.',
      groups,['Compute','Communication','Combined'],4)

v = samples('personal',3)
table('variation','runs mean_s median_s min_s max_s sample_sd_s cv_pct',
      [[len(v),mean(v),median(v),min(v),max(v),stdev(v),100*stdev(v)/mean(v)]])
chart('08_variation','Part 3 · repeated runtime (s)',
      f'Personal dataset, 64 ranks. Mean {mean(v):.3f} s, sample SD {stdev(v):.3f} s, CV {100*stdev(v)/mean(v):.2f}%.',
      [(f'Run {i}',[x]) for i,x in enumerate(v,1)],['Progress on'],3)

# Published reference times from the assignment README, "Times to beat".
reference = {'mnist':1.9,'sift1m':171,'gist1m':381}
faiss = []
for d,ref in reference.items():
    best,part = min((low,i) for data,i,n,avg,low,high in summary if data==d)
    faiss.append([d,part,best,ref,best/ref])
table('faiss','data part best_s reference_s ratio',faiss)
chart('09_faiss','Best observed runtime divided by FAISS runtime (×)',
      'README reference uses 128 ranks and single precision. Our runs use 64 ranks and double precision.',
      [(d.upper(),[ratio,1]) for d,_,_,_,ratio in faiss],['Best observed','FAISS reference'])

page = """<!doctype html><meta charset="utf-8"><title>MPI kNN · Aristotle</title>
<style>body{background:#eaf0f5;font:16px sans-serif;color:#142d46;max-width:900px;margin:32px auto}
svg{display:block;width:100%;height:auto;margin:22px 0;break-inside:avoid}
table{width:100%;background:white;border-collapse:collapse;font-size:13px}
td,th{padding:7px;text-align:right;border-bottom:1px solid #dae1ea}th{background:#163450;color:white}
@media print{svg{max-height:85vh}h2{break-after:avoid}}</style>
<h1>MPI kNN · Aristotle</h1><p>27 application runs and 9 ring measurements. Timings exclude input loading.</p>"""
page = page.replace('27 application runs and 9',f'{len(times)} application runs and {len(overlap)}')
page += ''.join(figures)
for name in ['timings','scaling','memory','progress','overlap_summary','variation','faiss']:
    page += '<h2>'+name.replace('_',' ').title()+'</h2><table>'
    with (tables/(name+'.csv')).open() as f:
        for i,row in enumerate(csv.reader(f)):
            tag = 'th' if i==0 else 'td'
            page += '<tr>'
            for cell in row:
                if i and '.' in cell:
                    cell = f'{float(cell):.4f}'
                page += f'<{tag}>{escape(cell)}</{tag}>'
            page += '</tr>'
    page += '</table>'
(plots/'results.html').write_text(page,encoding='utf-8')
print(f'{len(times)} matched runs, {len(overlap)} ring measurements, {len(figures)} charts.')
