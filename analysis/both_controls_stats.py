"""Statistics of the both-control image design S_2 (Supplementary Section S4, Table both-controls).

    python analysis/both_controls_stats.py hr|r3dg

Reads the stored evaluations and the summaries of experiments/both_controls_image.py; prints pooled changes with
identity- or scene-level bootstrap intervals (20,000 resamples). In the printout B denotes S_2.
"""
import json,sys,numpy as np
from pathlib import Path
R=Path('/media/ubuntu3/data1/YZL/RePAC/outputs'); V=Path('/media/ubuntu3/data1/YZL/crc_verify/both_controls')
rd=lambda p: json.loads(Path(p).read_text()); rng=np.random.default_rng(0)
def boot(x):
    x=np.array(x); m=x.mean(); b=rng.choice(x,(20000,len(x))).mean(1); return m,np.percentile(b,2.5),np.percentile(b,97.5)
def report(name, units, rates, get):
    # get(u,rate,design) -> (resp, img)
    for metric,ix in [('response',0),('source image',1)]:
        print(f'== {name} {metric}')
        for a,b in [('B_sh','S_sh'),('R_sh','B_sh'),('R_sh','S_sh'),('B_id','S_id'),('R_id','B_id')]:
            per=[np.mean([get(u,r,a)[ix]/get(u,r,b)[ix] for r in rates])-1 for u in units]
            m,l,h=boot(per); rr=[100*(np.mean([get(u,r,a)[ix]/get(u,r,b)[ix] for u in units])-1) for r in rates]
            print(f'  {a}/{b}-1 pooled {100*m:+.1f}% [{100*l:+.1f},{100*h:+.1f}]  per-rate '+' '.join(f'{x:+.1f}' for x in rr)+f'  units better {sum(p<0 for p in per)}/{len(per)}')
if sys.argv[1]=='hr':
    H2=R/'allocation_headroom_h2_20261118/hravatar'; H3=R/'rate_tiers_h3_20261118/hravatar'
    units=['biden','marcel','nf_01','nf_03','obama','person_0000','yufeng']; rates=['t144','t176','t208']
    st={}
    for u in units:
        j=rd(H2/'eval'/u/'judge'/'results.json'); al=j['_alias']; st[(u,'t176')]={n:j[al.get(n,n)]['metrics'] for n in set(al)}
        for t in ('t144','t208'):
            k=rd(H3/u/t/'results.json'); st[(u,t)]={n:k['res'][k['alias'][n]]['metrics'] for n in k['alias']}
        s=rd(V/'hravatar'/u/'summary.json')
        for t in rates:
            for n in ('B_id','B_sh'): st[(u,t)][n]=s[f'{t}_{n}']['metrics']
    get=lambda u,r,d:(st[(u,r)][d]['mv_relight_delta']['mae'],st[(u,r)][d]['mv_captured']['mae'])
    report('HRAvatar',units,rates,get)
else:
    H4B=R/'r3dg_allocation_h4b_20261119'; units=[u for u in ["hotdog","air_baloons","chair","jugs","lego","ficus","ship","drums"] if (V/"r3dg"/"summary"/u/"summary.json").exists()]; rates=['b8','b10','b12']
    st={}
    for u in units:
        j=rd(H4B/'eval'/u/'results.json'); s=rd(V/'r3dg'/'summary'/u/'summary.json')
        for t in rates:
            st[(u,t)]={n:j[t][n]['metrics'] for n in j[t]}
            for n in ('B_id','B_sh'): st[(u,t)][n]=s[f'{t}_{n}']['metrics']
        print(u, s.get('check_U_b10'))
    get=lambda u,r,d:(st[(u,r)][d]['relight_delta'],st[(u,r)][d]['image_original'])
    report('R3DG',units,rates,get)
