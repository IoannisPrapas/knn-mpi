"""Run from the root of knn-mpi. Uses only Python 3.9+ standard library."""
import csv
import io
import math
import os
from pathlib import Path
import tempfile

def check(ok, msg):
    if not ok:
        raise SystemExit(msg)

def rows(name):
    with open(name, newline='') as f:
        return list(csv.reader(f))

def key(row):
    return tuple(row[:2])

def positive(s):
    return math.isfinite(float(s)) and float(s) > 0

def save(path, data):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as t:
        t.write(data)
    os.chmod(t.name, path.stat().st_mode & 0o777)
    os.replace(t.name, path)

header = 'job step data part p thread total'.split()
extra = 'mode ring_s comm_step comm_s'.split()
path = Path('times.csv')
script = Path('scripts/make_results.py')
source = script.read_text()
old, *records = rows(path)
check(old in [header, header + extra], 'Unexpected times.csv header')
base = [r for r in records if len(old)==7 or r[7]=='standard']
check(len(base)==27 and len(set(map(key,base)))==27, 'Expected 27 distinct standard runs')
check(all(len(r)==len(old) and positive(r[6]) for r in records), 'Invalid totals')
check(set(map(key,base)) <= set(map(key,rows('memory.csv')[1:])), 'Missing memory data')
out = [header + extra] + [r[:7]+['standard','','',''] for r in base]
raw = rows('overlap.csv')[1:]
ring = {key(r):r for r in raw}
check(len(raw)==len(ring)==9, 'Expected 9 distinct ring measurements')
for job,p,thread in [('2829584','64','1'),('2829601','64','0'),('2829602','128','0')]:
    lines = Path('knn-overlap-personal-'+job+'.out').read_text().splitlines()
    check('===== OVERLAP EXPERIMENT COMPLETED =====' in lines, 'Incomplete job '+job)
    totals = [s.split(',')[1:] for s in lines if s.startswith('BENCH_TOTAL_CSV,')]
    measurements = [s.split(',')[1:] for s in lines if s.startswith('OVERLAP_CSV,')]
    check(len(totals)==2 and len(measurements)==3, 'Unexpected step count '+job)
    for i,mode in enumerate(('compute','comm','combined')):
        r = measurements[i]
        check(r==ring.get((job,str(i))) and r[:-1]==[job,str(i),mode,p,thread] and positive(r[-1]), 'Ring mismatch '+job)
    for i in (0,2):
        t = totals[i//2]
        check(t[:-1]==[job,str(i),'personal','1',p,thread] and positive(t[-1]), 'Total mismatch '+job)
        # Step 1 has no application output. Keep its transfer time with step 2.
        out.append(t+ [measurements[i][2],measurements[i][-1]] + (['1',measurements[1][-1]] if i else ['','']))
check(len(set(map(key,out[1:])))==33, 'Duplicate job/step')
check(old==header or [old]+records==out, 'Existing extended records differ')
anchor = """times = read('times.csv')
memory = read('memory.csv')
overlap = read('overlap.csv')"""
replacement = """# Keep diagnostic runs out of application averages and scaling curves.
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
    raise ValueError('Ring timings disagree with overlap.csv')"""
if replacement not in source:
    check(source.count(anchor)==1,'Unknown analysis script. No files written.')
    source = source.replace(anchor,replacement)
compile(source,str(script),'exec')
buf = io.StringIO()
csv.writer(buf,lineterminator='\n').writerows(out)
if script.read_text()!=source:
    save(script,source)
if path.read_text()!=buf.getvalue():
    save(path,buf.getvalue())
print('Verified 27 standard runs, 6 benchmark totals and 9 ring measurements.')
