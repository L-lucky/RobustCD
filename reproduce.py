"""Replay the article's statistical analyses from portable derived data."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate import f1, read, save, spatial, FIELDS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
SEEDS = {42, 1234, 3047}


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys.split())].append(row)
    return result


def report(name, rows):
    save(OUT / (name+'.csv'), rows)


def degradation():
    configs = {r['code']: r for r in read(DATA/'config.csv')}
    scores = defaultdict(dict)
    clean = {}
    for r in read(DATA/'counts.csv'):
        c, ds = r['code'], r['ds']
        a = np.array([int(r[k]) for k in FIELDS])
        assert ds == configs[c]['dataset'] and a.sum() == int(configs[c]['n'])*65536
        if r['side'] == 'clean':
            assert c not in clean
            clean[c] = (f1(a), a[0]+a[2])
            continue
        assert a[0]+a[2] == clean[c][1]
        block = scores[ds,c,r['family'],int(r['level'])]
        key = int(r['seed']), r['side']
        assert key not in block
        block[key] = f1(a)
    assert len(scores)==231 and len(clean)==11
    report('I_clean',[dict(code=c,clean=v[0]) for c,v in clean.items()])
    pairs = []
    for (ds,c,f,l), block in sorted(scores.items()):
        seeds = [2026,2027,2028] if f in ('gaussian_noise','haze','local_shift') else [0]
        assert len(block)==2*len(seeds)
        a,b = np.array([[block[s,t] for s in seeds] for t in ('T1','T2')])
        x,y = a.mean(),b.mean()
        g = 100*(x-y)
        pairs.append(dict(ds=ds,code=c,family=f,level=l,repeats=len(a),T1=x,T2=y,
                          W=min(x,y),gap=g,B1=max(g,0),B2=max(-g,0),
                          low=min(a-b)*100,high=max(a-b)*100))
    report('pairs',pairs)
    report('II_families',[dict(ds=d,family=f,miss=sum(r['B2']>0 for r in z),
                                max_pp=max(r['B2'] for r in z))
                          for (d,f),z in groups(pairs,'ds family').items()])
    summary, selection = [], []
    for (ds,), panel in groups(pairs,'ds').items():
        for side in ('T1','T2'):
            b = np.array([r['B'+side[1]] for r in panel])
            row = dict(ds=ds,side=side,n=len(panel),miss=sum(b>0),ge1=sum(b>=1),
                       mean_pp=b.mean(),max_pp=b.max())
            for threshold in (.60,.65,.70,.75):
                ok = [r for r in panel if r[side]>=threshold]
                row[f'{threshold:.2f}'] = f'{sum(r["W"]<threshold for r in ok)}/{len(ok)}'
            losses = []
            for (f,l), options in groups(panel,'family level').items():
                pick = max(options,key=lambda r:r[side])
                best = max(options,key=lambda r:r['W'])
                losses.append(100*(best['W']-pick['W']))
                selection.append(dict(ds=ds,side=side,family=f,level=l,chosen=pick['code'],
                                      best=best['code'],shortfall_pp=losses[-1]))
            assert len(losses)==21
            summary.append(dict(**row,below=sum(x>0 for x in losses),gt1=sum(x>1 for x in losses),
                                mean_short_pp=np.mean(losses),max_short_pp=max(losses)))
    report('III_summary',summary)
    report('selection',selection)
    b = np.array([r['B2'] for r in pairs])
    stable = sum(r['low']*r['high']>0 for r in pairs if r['repeats']==3)
    print('I-III: T2 misses, >=1 pp, peak pp, stable signs:',sum(b>0),sum(b>=1),max(b),stable)
    assert (sum(b>0),sum(b>=1),round(max(b),2),stable)==(44,11,33.67,98)
    assert sum(r['W']<.70<=r['T2'] for r in pairs)==2 and sum(r['T2']>=.70 for r in pairs)==192


def order_test():
    rows = list(read(DATA/'order_index.csv'))
    with np.load(DATA/'order.npz',allow_pickle=False) as z:
        a = z['counts']
    assert a.shape==(264,2,128,4) and np.all(a.sum(-1)==16*65536)
    for r,x in zip(rows,a):
        r['counts'] = x
    w = np.random.default_rng(2026).multinomial(128,[1/128]*128,10000).astype(float)
    out = []
    for (train,order,f,l), panel in groups(rows,'training order family level').items():
        assert len(panel)==3 and {int(r['train_seed']) for r in panel}==SEEDS
        x = np.stack([r['counts'] for r in panel])
        t1,t2 = f1(x.sum(2)).mean(0)
        gap = 100*(t1-t2)
        lo,hi = '',''
        if f in ('local_shift','haze') and l=='3':
            z = f1(w@x).mean(0)
            lo,hi = np.quantile(100*(z[0]-z[1]),[.025,.975])
        out.append(dict(training=train,order=order,family=f,level=l,T1=t1,T2=t2,
                        image_gap_pp=gap,slot_gap_pp=gap if order=='canonical' else -gap,
                        low_pp=lo,high_pp=hi))
    report('VIII_order',out)
    for key,panel in groups(out,'training order').items():
        n = sum(r['image_gap_pp']>0 for r in panel)
        print(key,'positive image gaps:',n,'/21')
        assert n==(18 if key==('swap_augmented','canonical') else 20)


def means(source,keys,fields):
    out = []
    for key,rs in groups(read(DATA/(source+'.csv')),keys).items():
        row = dict(zip(keys.split(),key))
        row.update({k:np.mean([float(r[k] or 'nan') for r in rs]) for k in fields.split()})
        row['runs'] = len(rs)
        if source=='attacks':
            row['epsilon_pixels'] = f"{float(row['epsilon_pixels']):.8f}"
            row.update(loss1=row['clean_f1']-row['t1_f1'],loss2=row['clean_f1']-row['t2_f1'],
                       gap=row['t1_f1']-row['t2_f1'])
        else:
            suffix = '_f1_drop' if source=='swap' else '_drop'
            row['slot_gap'] = row['slot2'+suffix]-row['slot1'+suffix]
            if source=='swap':
                row['flip_gap'] = row['slot2_flip_rate']-row['slot1_flip_rate']
        out.append(row)
    report(source,out)


def linkage():
    from controls import ranks, partial
    out = []
    for (code,),rs in groups(read(DATA/'linkage.csv'),'code').items():
        for cohort in ['all','exact'] if code=='C05' else ['all']:
            x = np.array([[float(r[k]) for k in ('gradient','gap','changed','clean')]
                          for r in rs if cohort=='all' or r['exact']=='True'])
            assert len(x)==(935 if cohort=='all' else 864)
            a,b = x[np.abs(x[:,1])>1e-12,:2].T
            hit = (a>0)==(b>0)
            out.append(dict(code=code,cohort=cohort,n=len(x),
                            rho=np.corrcoef(ranks(x[:,0]),ranks(x[:,1]))[0,1],
                            partial=partial(x),non_ties=len(a),hits=sum(hit),fixed_t2=sum(b>0),
                            accuracy=hit.mean(),balanced=(hit[b>0].mean()+hit[b<0].mean())/2))
    report('IX_linkage',out)


def sparse():
    out = []
    cached = {(r['group'],r['state'],r['seed']):[int(float(r[k])) for k in FIELDS]
              for r in read(DATA/'errors.csv')}
    for (mask,side),rs in groups(read(DATA/'sparse.csv'),'mask port').items():
        for state in ('clean','attack'):
            values = []
            for (seed,),z in groups(rs,'seed').items():
                assert len(set(r['sample_index'] for r in z))==len(z)==2048
                c = np.array([[int(r['clean_'+k]) for k in FIELDS] for r in z])
                x = c if state=='clean' else np.array([[int(r[k]) for k in FIELDS] for r in z])
                assert np.all(x[:,0]+x[:,2]==c[:,0]+c[:,2])
                if mask=='ARS':
                    ref = 'clean' if state=='clean' else side+'_attacked'
                    pos = c[:,0]+c[:,2]>0
                    for group,part in [('all',x),('change_present',x[pos]),('no_change',x[~pos])]:
                        assert np.array_equal(part.sum(0),cached[group,ref,seed])
                t,p,n,_ = x.sum(0)
                _,fp,_,tn = x[c[:,0]+c[:,2]==0].sum(0)
                precision,recall = t/(t+p),t/(t+n)
                values.append([f1(x.sum(0)), f1(c.sum(0))-f1(x.sum(0)),precision,recall,
                               1-recall,1-precision,fp/(fp+tn)])
                if state=='attack':
                    s,l,m = np.mean([[float(r[k]) for k in ('ssim','lpips','mse')] for r in z],0)
                    values[-1].extend([s,l,-10*np.log10(m)])
                else:
                    values[-1].extend([1,0,np.inf])
            keys = 'F1 loss precision recall omission commission FPR_empty SSIM LPIPS PSNR'.split()
            out.append(dict(mask=mask,port=side,state=state,**dict(zip(keys,np.mean(values,0)))))
    report('XI_XII_sparse',out)


if __name__=='__main__':
    import controls
    OUT.mkdir(exist_ok=True)
    report('VII_trajectory',controls.trajectory)
    report('X_fusion',controls.fusion)
    degradation()
    order_test()
    means('attacks','code attack epsilon_pixels','clean_f1 t1_f1 t2_f1 t1_ssim t2_ssim t1_lpips t2_lpips')
    means('swap','condition epsilon_pixels','clean_f1 slot1_f1_drop slot2_f1_drop slot1_flip_rate slot2_flip_rate')
    means('training','regime evaluation_order','clean_f1 slot1_drop slot2_drop')
    linkage()
    sparse()
    spatial(DATA,OUT,2000,2026)
    from verify import verify
    verify()
    print('Replay completed. See outputs/.')
