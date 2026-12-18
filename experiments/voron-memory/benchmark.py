#!/usr/bin/env python3
"""Pilot: prototype pruning for a bounded 1-NN experience router.
No LLM, no phone; digits dataset is a proxy for labeled experience.
Python 3 + NumPy + scikit-learn. Test split is never used in selection.
"""
import argparse
import itertools
import json
import math
import platform
import time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import sklearn

FRACTIONS = (1.0, .5, .2, .05)
SEEDS = (13, 37, 71)

def distances(a, b):
    # Dense squared Euclidean distances, float32 with nonnegative clamp.
    return np.maximum((a*a).sum(1)[:,None] + (b*b).sum(1)[None,:] - 2*(a @ b.T), 0)

def ccv_formula(x, y, l):
    n = len(y)
    d = distances(x, x)
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, axis=1, kind="stable")[:, :n-1]
    k = (y[:,None] != y[order]).mean(0)
    return sum(k[m-1]*math.comb(n-1-m,l-1)/math.comb(n-1,l)
               for m in range(1,n-l+1))

def ccv_exhaustive(x, y, l):
    n = len(y)
    d = distances(x,x)
    losses = []
    for train in itertools.combinations(range(n),l):
        hold = sorted(set(range(n))-set(train))
        idx = np.array(train)
        losses.append(np.mean(y[idx[d[np.ix_(hold, idx)].argmin(1)]] != y[hold]))
    return float(np.mean(losses))

def prune_ccv(x, y, budgets):
    """Fixed-reference leave-one-out loss (CCV for l=n-1 initially).
    Greedily evict prototype causing smallest loss change. At later steps
    this is a fixed-reference LOO proxy, not the original full CCV theorem.
    Recompute impacted rows only. Preserve at least two prototypes per class.
    """
    n = len(y)
    d = distances(x,x)
    np.fill_diagonal(d,np.inf)
    order = np.argsort(d,axis=1,kind="stable")
    active = np.ones(n,dtype=bool)
    rows = np.arange(n)
    first, second = order[:,0].copy(), order[:,1].copy()
    counts = np.bincount(y)
    out = {n: (np.arange(n),0.0,float(np.mean(y[first]!=y)))}
    wanted = set(budgets)
    t0 = time.perf_counter()
    for size in range(n, min(budgets), -1):
        err1 = (y[first]!=y).astype(np.int32)
        err2 = (y[second]!=y).astype(np.int32)
        delta = np.bincount(first, weights=err2-err1,minlength=n)
        eligible = active & (counts[y]>2)
        delta[~eligible] = np.inf
        pick = int(np.argmin(delta))
        assert eligible[pick]
        active[pick] = False
        counts[y[pick]] -= 1
        affected = rows[(first==pick)|(second==pick)]
        if len(affected):
            rank = order[affected]
            mask = active[rank] & (rank != affected[:,None])
            p1 = mask.argmax(1)
            mask[np.arange(len(affected)),p1] = False
            p2 = mask.argmax(1)
            first[affected] = rank[np.arange(len(affected)),p1]
            second[affected] = rank[np.arange(len(affected)),p2]
        if size-1 in wanted:
            out[size-1] = (np.flatnonzero(active), time.perf_counter()-t0,
                           float(np.mean(y[first]!=y)))
    return out, d.nbytes+order.nbytes

def class_quota(y, budget):
    classes, cnt = np.unique(y,return_counts=True)
    raw = cnt/cnt.sum()*budget
    q = np.maximum(2,np.floor(raw).astype(int))
    while q.sum()<budget:
        i=np.argmax(np.where(q<cnt,raw-q,-np.inf))
        q[i]+=1
    while q.sum()>budget:
        i=np.argmax(np.where(q>2,q-raw,-np.inf))
        q[i]-=1
    return zip(classes,q)

def baseline(x,y,budget,seed,method):
    t0=time.perf_counter()
    rng=np.random.default_rng(seed)
    ids=[]
    for c,q in class_quota(y,budget):
        pool=np.flatnonzero(y==c)
        if method=="stratified_random":
            ids.extend(rng.choice(pool,q,replace=False))
        else:
            # Farthest-first within each class, starting at nearest-to-mean.
            z=x[pool]
            i=int(((z-z.mean(0))**2).sum(1).argmin())
            chosen=[i]
            nearest=((z-z[i])**2).sum(1)
            for _ in range(1,q):
                nearest[chosen]=-1
                j=int(nearest.argmax())
                chosen.append(j)
                nearest=np.minimum(nearest,((z-z[j])**2).sum(1))
            ids.extend(pool[chosen])
    return np.array(sorted(ids)),time.perf_counter()-t0

def evaluate(x,y,xt,yt,ids,repeats):
    z=x[ids].copy(); labels=y[ids].copy()
    def predict():
        return labels[distances(xt,z).argmin(1)]
    pred=predict()
    ts=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        assert np.array_equal(pred,predict())
        ts.append((time.perf_counter_ns()-start)/1e3/len(yt))
    per_class={str(c):float(np.mean(pred[yt==c]==c)) for c in np.unique(yt)}
    return {"correct":int((pred==yt).sum()),"test_count":len(yt),
            "accuracy":float(np.mean(pred==yt)), "min_class_accuracy":min(per_class.values()),
            "per_class_accuracy":per_class,"prototype_payload_bytes":z.nbytes+labels.nbytes,
            "batch_us_per_query_median":float(np.median(ts)), "timing_samples":ts}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results.json"))
    p.add_argument("--repeats",type=int,default=15)
    a=p.parse_args()
    assert a.repeats>0
    # Exact CCV identity on a finite seven-object toy corpus with stable ties.
    xx=np.array([[0],[1],[2],[4],[7],[11],[16]],dtype=np.float32)
    yy=np.array([0,0,1,1,0,1,1],dtype=np.int32)
    checks=[]
    for l in (1,3,6):
        theory=ccv_formula(xx,yy,l); enumerated=ccv_exhaustive(xx,yy,l)
        assert abs(theory-enumerated)<1e-12
        checks.append({"l":l,"formula":theory,"enumerated":enumerated})
    ds=load_digits()
    x=ds.data.astype(np.float32)/16
    y=ds.target.astype(np.int32)
    rows=[]; adaptive=[]; pruning_runs=[]
    for seed in SEEDS:
        train,test=train_test_split(np.arange(len(y)),test_size=.33,random_state=seed,stratify=y)
        xx,yy=x[train],y[train]; xt,yt=x[test],y[test]
        budgets=[max(2*len(np.unique(yy)),round(len(train)*f)) for f in FRACTIONS]
        t0=time.perf_counter()
        selected,workspace=prune_ccv(xx,yy,budgets)
        total_pruning_s=time.perf_counter()-t0
        pruning_runs.append({"seed":seed,"total_seconds":total_pruning_s,"two_workspace_arrays_bytes":workspace})
        for frac,budget in zip(FRACTIONS,budgets):
            methods=("full",) if frac==1 else ("ccv_prune","stratified_random","farthest_first")
            for method in methods:
                if method in ("full","ccv_prune"):
                    ids,sec,loss=selected[budget]
                else:
                    ids,sec=baseline(xx,yy,budget,seed,method)
                    loss=None
                assert len(ids)==budget and len(set(ids))==budget
                assert len(np.unique(yy[ids]))==len(np.unique(yy))
                if method=="ccv_prune":
                    d=distances(xx,xx[ids])
                    d[ids,np.arange(len(ids))]=np.inf
                    assert abs(loss-float(np.mean(yy[ids[d.argmin(1)]]!=yy)))<1e-12
                rows.append(dict(seed=seed,fraction=frac,budget=budget,method=method,
                                 selection_loop_seconds=sec,
                                 fixed_reference_loo_loss=loss,
                                 **evaluate(xx,yy,xt,yt,ids,a.repeats)))
        # Independent calibration for an adaptive budget; never select using test.
        fit,cal=train_test_split(train,test_size=.25,random_state=seed+100,stratify=y[train])
        xf,yf=x[fit],y[fit]; xc,yc=x[cal],y[cal]
        abudgets=[max(2*len(np.unique(yf)),round(len(fit)*f)) for f in FRACTIONS]
        t0=time.perf_counter()
        aset,aws=prune_ccv(xf,yf,abudgets)
        wall=time.perf_counter()-t0
        def acc(ids):
            return float(np.mean(yf[ids[distances(xc,xf[ids]).argmin(1)]]==yc))
        scores={b:acc(aset[b][0]) for b in abudgets}
        threshold=scores[abudgets[0]]-.02
        chosen=min(b for b in abudgets if scores[b]>=threshold)
        adaptive.append({"seed":seed,"fit_count":len(fit),"calibration_count":len(cal),
                         "threshold_cal_accuracy":threshold,
                         "calibration_accuracy_by_budget":scores,"chosen_budget":chosen,
                         "chosen_fraction":chosen/len(fit),"selection_wall_seconds":wall,
                         "two_workspace_arrays_bytes":aws,
                         "test_selected":evaluate(xf,yf,xt,yt,aset[chosen][0],a.repeats),
                         "test_full":evaluate(xf,yf,xt,yt,aset[abudgets[0]][0],a.repeats)})
        print(seed,"pruning wall seconds",round(total_pruning_s,3),flush=True)
    report={"scope":"offline 1-NN on digits; not LLM, RAG, mobile or continual learning",
            "versions":{"python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__,
                        "machine":platform.machine(),"system":platform.system()},
            "split":"3 stratified random splits, 67% train/33% untouched test; overlapping splits",
            "fractions":FRACTIONS,"seeds":SEEDS,"ccv_formula_checks":checks,
            "selection_workspace_two_arrays_bytes_last_split":workspace,
            "timing":"warm batch dense NumPy prediction, median microseconds/query; includes distance temporary; not single-query latency or RSS",
            "rows":rows,"pruning_runs":pruning_runs,"adaptive_calibration":adaptive}
    with a.out.open("x") as f: json.dump(report,f,indent=2)
    for r in adaptive:
        print("adaptive",r["seed"],round(r["chosen_fraction"],3),round(r["test_selected"]["accuracy"]*100,2),round(r["test_full"]["accuracy"]*100,2))
    for frac in FRACTIONS:
        for method in ("full","ccv_prune","stratified_random","farthest_first"):
            z=[r for r in rows if r["fraction"]==frac and r["method"]==method]
            if z:
                print(frac,method,round(np.mean([r["accuracy"] for r in z])*100,2),
                      round(np.mean([r["batch_us_per_query_median"] for r in z]),2),
                      z[0]["prototype_payload_bytes"])
if __name__=="__main__":
    main()
