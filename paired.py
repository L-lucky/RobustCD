"""Optional PyTorch adapter: run all seven perturbation families on a user model."""
import numpy as np
import torch
from evaluate import pixel_counts, f1, FIELDS
from degradations import LEVELS, RANDOM, matched, sc1_noise


@torch.inference_mode()
def evaluate_pairs(predict, batches, dataset, code, device='cpu', seeds=(2026,2027,2028)):
    """Return pooled counts for a single detector. predict(a,b) must return N,2,H,W logits."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Supply unique field seeds')
    totals = {}
    seen = set()
    for index,(a,b,labels,names) in enumerate(batches):
        if a.shape!=b.shape or a.ndim!=4 or a.shape[1]!=3 or len(names)!=len(a):
            raise ValueError('Expected paired NCHW RGB and one name per pair')
        if any(x.device.type!='cpu' or x.dtype!=torch.float32 or not torch.isfinite(x).all()
               or x.min()<0 or x.max()>1 for x in (a,b)):
            raise ValueError('Expected finite float32 CPU inputs in [0,1]')
        if seen.intersection(names) or len(set(names))!=len(names):
            raise ValueError('Repeated sample key')
        seen.update(names)
        def update(x,y,f,level,s,side):
            logits = predict(x.to(device),y.to(device))
            if logits.shape!=(len(a),2,*a.shape[2:]) or not torch.isfinite(logits).all():
                raise ValueError('Expected finite two-class logits at label resolution')
            key = f,level,s,side
            counts = pixel_counts(labels,logits.argmax(1).cpu().numpy())
            totals[key] = totals.get(key,0)+counts

        update(a,b,'clean',0,0,'clean')
        for f in LEVELS:
            for level in (1,2,3):
                for seed in seeds if f in RANDOM else (0,):
                    if f=='gaussian_noise':
                        u,v,_ = sc1_noise(a.to(device),b.to(device),level,seed,index)
                    else:
                        u,v,_ = matched(a,b,names,dataset,f,level,seed)
                    update(u,b,f,level,seed,'T1')
                    update(a,v,f,level,seed,'T2')
    if not seen:
        raise ValueError('No pairs')
    return [dict(code=code,ds=dataset,family=f,level=l,seed=s,source='custom',
                 side=t,**dict(zip(FIELDS,c))) for (f,l,s,t),c in totals.items()]


if __name__=='__main__':
    # Deterministic toy predictor and equal inputs: paired scores must agree.
    torch.set_num_threads(1)
    def toy(a,b):
        value = (a+b).mean(1)-1
        return torch.stack((-value,value),1)
    a = torch.rand(2,3,32,32,generator=torch.Generator().manual_seed(1))
    gt = toy(a,a).argmax(1).numpy()
    rows = evaluate_pairs(toy,[(a,a,gt,['one','two'])],'demo','toy')
    scores = [f1([r[k] for k in FIELDS]) for r in rows]
    assert len(rows)==79 and scores[0]==1 and np.array_equal(scores[1::2],scores[2::2])
    print('Toy CPU test passed: clean + 39 matched pairs.')
