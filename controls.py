"""Offline, read-only replay. Python >=3.10 and numpy. No checkpoints or images needed."""
import csv,hashlib
from collections import defaultdict
from pathlib import Path


import numpy as np

root=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Run without -O; validation relies on assertions.')
for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
    code,name=line.split('  ',1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=code: raise ValueError(name)
def rows(name):
    with (root/'data'/(name+'.csv')).open(encoding='utf8',newline='') as f: yield from csv.DictReader(f)
seeds=(42,1234,3047)
def matrix(r):
    a=np.array([[int(r[p+'_'+k]) for k in ('tp','fp','fn','tn')] for p in ('clean','t1','t2')])
    assert (a>=0).all() and (a.sum(1)==65536).all() and np.ptp(a[:,0]+a[:,2])==0
    return a
def f1(a):
    t,p,n,_=a.T
    assert np.all(2*t+p+n>0)
    return 2*t/(2*t+p+n)
def summary(title,a):
    t=a.mean(0)
    d=a[:,1]-a[:,2]
    print(title,'mean clean,T1,T2:',*(f'{v:.6f}' for v in t),'gap pp: %.4f [%.4f,%.4f]'%(100*d.mean(),100*min(d),100*max(d)))
    return d
print('2. WHU trajectory and grid check / VII; post hoc spatial deletion')
win={r['name']:tuple(int(r[k]) for k in ('x','y','width','height','changed_pixels')) for r in rows('windows')}
assert len(win)==2369 and len(set(win.values()))==2369
idx={k:i for i,k in enumerate(win)}
x,y,w,h,size=np.array(list(win.values())).T
assert (w==256).all() and (h==256).all() and (size>=66).all()
assert min(x)>=0 and min(y)>=0 and max(x+w)==11265 and max(y+h)==15354
times=(20,50,100)
a=np.full((3,3,len(win),3,4),-1,dtype=np.int64)
for r in rows('trajectory'):
    i=idx[r['sample_name']]
    k=(times.index(int(r['steps'])),seeds.index(int(r['seed'])),i)
    assert (a[k]<0).all() and float(r['epsilon_pixels'])==8 and float(r['alpha_pixels'])==.4
    a[k]=matrix(r)
    assert a[k][0,0]+a[k][0,2]==size[i]
assert (a>=0).all()
masks={'all':x>=0}
for u in (0,128):
    for v in (0,128):
        m=(x%256==u)&(y%256==v)
        assert len(set(zip(x[m],y[m])))==sum(m)
        masks['grid %d,%d'%(u,v)]=m
assert sum(sum(m) for k,m in masks.items() if k!='all')==2330
# Half-open pixel rectangles. Remove every window touching the excluded quarter.
for l,rgt in ((0,5632),(5632,11265)):
    for top,bot in ((0,7677),(7677,15354)):
        masks['omit %d,%d'%(l,top)]=~((x<rgt)&(x+w>l)&(y<bot)&(y+h>top))
masks['left']=x+w<=5632
masks['right']=x>=5632
trajectory=[]
for name,m in masks.items():
    print(name,'retained',sum(m))
    for t,part in zip(times,a):
        out=np.stack([f1(s[m].sum(0)) for s in part])
        d=summary(str(t),out)
        trajectory.append(dict(subset=name,n=sum(m),steps=t,loss1=np.mean(out[:,0]-out[:,1]),loss2=np.mean(out[:,0]-out[:,2]),gap_pp=d.mean()*100,min_pp=min(d)*100,max_pp=max(d)*100))
        if name=='all': assert round(float(d.mean()),4)=={20:-.0755,50:.0354,100:.078}[t]
print('3. Matched fusion and exchange / X')
runs=defaultdict(dict)
for r in rows('matched'):
    k=(r['variant'],int(r['training_seed']))
    i=int(r['sample_index'])
    assert i not in runs[k] and float(r['epsilon_pixels'])==8 and int(r['steps'])==20
    runs[k][i]=matrix(r)
assert len(runs)==6 and all(set(g)==set(range(2048)) for g in runs.values())
z=[]
for v in ('native_matched','symmetric_native'):
    out=np.stack([f1(sum(runs[v,s].values())) for s in seeds])
    summary(v,out)
    print('Gap SD',np.std(out[:,1]-out[:,2],ddof=1))
    z.append(out)
    print('SD:',np.round(out.std(0,ddof=1),6))
print('paired lower-score changes pp:',np.round(100*(z[1][:,1:].min(1)-z[0][:,1:].min(1)),4))
fusion=[]
native,sym=[np.column_stack((q,q[:,1]-q[:,2])) for q in z]
for name,q in [('Native',native),('Symmetric',sym)]:
    for stat,vals in [('mean',q.mean(0)),('sd',q.std(0,ddof=1))]:
        fusion.append(dict(variant=name,stat=stat,**dict(zip(('clean','T1','T2','gap'),vals))))
for s,vals in zip(seeds,100*(sym-native)):
    fusion.append(dict(variant='delta_pp',stat=s,**dict(zip(('clean','T1','T2','gap'),vals))))
tests=set()
for r in rows('exchange'):
    k=int(r['training_seed']),int(r['sample_index']),r['condition']
    assert k not in tests and k[0] in seeds and 0<=k[1]<2048 and r['variant']=='symmetric_native'
    tests.add(k)
    assert float(r['logit_max_abs'])==float(r['probability_max_abs'])==int(r['prediction_disagreement_pixels'])==0
assert len(tests)==18432 and len({k[2] for k in tests})==3
print('Exact exchange checks:',len(tests))
print('4. Section V: exploratory original-image detail association')
def ranks(x):
    _,inv,n=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)/2)[inv]
def partial(a):
    r=np.stack([ranks(c) for c in a.T],axis=1)
    Y=r[:,:2]
    X=np.column_stack([np.ones(len(a)),r[:,2:]])
    residual=Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]
    return np.corrcoef(residual.T)[0,1]
for ds in ('LEVIR','SYSU'):
    by=defaultdict(dict)
    scenes={}
    for r in rows(ds):
        n,s=r['name'],int(r['seed'])
        m=matrix(r)
        assert s not in by[n] and m[0,0]+m[0,2]==int(r['changed'])>0 and int(r['valid'])>=1024
        clean,u,v=f1(m)
        delta=np.log1p(float(r['v2']))-np.log1p(float(r['v1']))
        by[n][s]=[delta,u-v,int(r['changed'])/65536,clean]
        scenes[n]=r['scene']
    assert all(set(g)==set(seeds) for g in by.values())
    A=np.array([np.mean(list(g.values()),axis=0) for g in by.values()])
    assert len(A)==(935 if ds=='LEVIR' else 3899)
    print(ds,'pairs',len(A),'raw rho %.5f, adjusted rho %.5f'%(np.corrcoef(ranks(A[:,0]),ranks(A[:,1]))[0,1],partial(A)))
    if ds=='LEVIR':
        groups=defaultdict(list)
        for i,n in enumerate(by): groups[scenes[n]].append(i)
        G=list(groups.values())
        rng=np.random.default_rng(20261218)
        samples=[partial(A[np.concatenate([G[i] for i in rng.integers(len(G),size=len(G))])]) for _ in range(2000)]
        print(len(G),'parent scenes; 95% percentile interval',np.round(np.percentile(samples,[2.5,97.5]),5))
