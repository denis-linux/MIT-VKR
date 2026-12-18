#!/usr/bin/env python3
"""C11 pilot: exact dense vs O(n) streaming selector and calibrated rejection.
Python is only the benchmark/dataset harness; core uses C11.
"""
import argparse, ctypes as C, json, platform, subprocess, time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import sklearn
HERE=Path(__file__).resolve().parent
P8=C.POINTER(C.c_uint8)
P32=C.POINTER(C.c_uint32)
P16=C.POINTER(C.c_uint16)
class Stats(C.Structure):
    _fields_=[("distance_calls",C.c_uint64),("workspace_bytes",C.c_uint64),("rescanned_rows",C.c_uint64)]
def ptr(x,t): return x.ctypes.data_as(t)
def select(lib,x,y,target,dense,repeats=3):
    x=np.ascontiguousarray(x,dtype=np.uint8); y=np.ascontiguousarray(y,dtype=np.uint8)
    out=np.empty(len(y)-target,dtype=np.uint32); stats=Stats(); ts=[]
    for _ in range(repeats):
        st=time.perf_counter_ns()
        rc=lib.aem_select(ptr(x,P8),ptr(y,P8),len(y),target,int(dense),ptr(out,P32),C.byref(stats))
        ts.append((time.perf_counter_ns()-st)/1e6)
        if rc: raise RuntimeError(f"select rc={rc}")
    assert len(set(out.tolist()))==len(out) and np.all(out<len(y))
    return out,dict(ms_median=float(np.median(ts)),ms_samples=ts,**{k:getattr(stats,k) for k,_ in stats._fields_})
def keep(n,order,budget):
    mask=np.ones(n,dtype=bool); mask[order[:n-budget]]=False
    return np.flatnonzero(mask)
def brute(x,y,target):
    # Independent exhaustive rescoring on tiny corpus; ties by increasing id.
    dx=x.astype(np.int32)
    d=((dx[:,None,:]-dx[None,:,:])**2).sum(2)
    np.fill_diagonal(d,np.iinfo(d.dtype).max)
    active=np.ones(len(y),bool); deleted=[]
    for _ in range(len(y)-target):
        candidates=[]
        for j in np.flatnonzero(active):
            if np.count_nonzero(active & (y==y[j]))<=2: continue
            z=active.copy();z[j]=False
            ids=np.flatnonzero(z)
            pred=y[ids[d[:,ids].argmin(1)]]
            candidates.append((np.count_nonzero(pred!=y),j))
        pick=min(candidates)[1];active[pick]=False;deleted.append(pick)
    return deleted
def route(lib,x,y,queries,repeats=1):
    x=np.ascontiguousarray(x,dtype=np.uint8);y=np.ascontiguousarray(y,dtype=np.uint8)
    q=np.ascontiguousarray(queries,dtype=np.uint8)
    out=np.empty(len(q),np.uint8); ds=np.empty(len(q),np.uint16); ms=np.empty(len(q),np.uint16)
    latency=[]; label=C.c_uint8();distance=C.c_uint16();margin=C.c_uint16()
    a,b=ptr(x,P8),ptr(y,P8)
    for rep in range(repeats+1): # warmup
        for i,v in enumerate(q):
            vp=ptr(v,P8); start=time.perf_counter_ns()
            rc=lib.aem_query(a,b,len(y),vp,C.byref(label),C.byref(distance),C.byref(margin))
            elapsed=(time.perf_counter_ns()-start)/1000
            if rc: raise RuntimeError(f"route rc={rc}")
            if rep: latency.append(elapsed)
            out[i]=label.value;ds[i]=distance.value;ms[i]=margin.value
    # Compare against independent vectorized distance on same records.
    d=((q.astype(np.int32)[:,None,:]-x.astype(np.int32)[None,:,:])**2).sum(2)
    ii=d.argmin(1); assert np.array_equal(out,y[ii]) and np.array_equal(ds,d[np.arange(len(q)),ii])
    alt=np.where(y[None,:]!=out[:,None],d,np.iinfo(d.dtype).max).min(1)
    assert np.array_equal(ms,alt-ds)
    return out,ds,ms,{"p50_us":float(np.percentile(latency,50)),"p95_us":float(np.percentile(latency,95)),
                    "payload_bytes":x.nbytes+y.nbytes,"samples":len(latency)}
def metrics(r,y,gate):
    pred,d,m,_=r; a=(d<=gate[0])&(m>=gate[1]); correct=(pred==y)
    return {"count":len(y),"accepted":int(a.sum()),"coverage":float(a.mean()),
            "accepted_errors":int((a&~correct).sum()),
            "accepted_accuracy":float(correct[a].mean()) if a.any() else None,
            "correct_accepted_fraction":float((a&correct).mean())}
def gate_cal(known,yk,unknown):
    # Objective and grid fixed before test; if no candidate qualifies, abstain.
    _,d,m,_=known
    grid=[(int(a),int(b)) for a in np.unique(np.quantile(d,np.linspace(0,1,21),method="nearest"))
          for b in np.unique(np.r_[0,np.quantile(m,np.linspace(0,1,21),method="nearest")])]
    viable=[]
    for g in grid:
        k=metrics(known,yk,g); u=metrics(unknown,np.full(len(unknown[0]),255),g)
        if k["accepted"] and k["accepted_errors"]/k["accepted"]<=.01 and u["coverage"]<=.05:
            viable.append((k["coverage"],-u["coverage"],-g[0],g[1],g))
    return max(viable)[-1] if viable else (-1,65536)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"results.json")
    p.add_argument("--cc",default="cc");a=p.parse_args()
    # Unique output avoids overwrite; shared library is reproducible build.
    subprocess.run([a.cc,"-std=c11","-O3","-Wall","-Wextra","-Werror","-pedantic","-shared","-fPIC",
                    str(HERE/"aem.c"),"-o",str(HERE/"libaem.so")],check=True)
    lib=C.CDLL(str(HERE/"libaem.so"))
    lib.aem_select.argtypes=[P8,P8,C.c_size_t,C.c_size_t,C.c_int,P32,C.POINTER(Stats)]
    lib.aem_select.restype=C.c_int
    lib.aem_select_budget.argtypes=[P8,P8,C.c_size_t,C.c_size_t,C.c_size_t,P32,C.POINTER(Stats),C.POINTER(C.c_int)]
    lib.aem_select_budget.restype=C.c_int
    lib.aem_query.argtypes=[P8,P8,C.c_size_t,P8,P8,P16,P16];lib.aem_query.restype=C.c_int
    rng=np.random.default_rng(42)
    tiny=rng.integers(0,17,(18,64),dtype=np.uint8); tiny[1]=tiny[0]; ty=np.repeat(np.arange(3,dtype=np.uint8),6)
    expect=brute(tiny,ty,6)
    for dense in (False,True):
        got,_=select(lib,tiny,ty,6,dense,1); assert got.tolist()==expect
    for cap,want_rc,want_mode in ((233,3,-1),(234,0,0),(882,0,1)):
        out=np.empty(12,np.uint32); stats=Stats(); mode=C.c_int(-2)
        rc=lib.aem_select_budget(ptr(tiny,P8),ptr(ty,P8),18,6,cap,ptr(out,P32),C.byref(stats),C.byref(mode))
        assert rc==want_rc and mode.value==want_mode
        if not rc: assert out.tolist()==expect and stats.workspace_bytes<=cap
    data=load_digits();x=data.data.astype(np.uint8);y=data.target.astype(np.uint8)
    rows=[];gates=[]
    for seed in (13,37,71):
        train,test=train_test_split(np.arange(len(y)),test_size=.33,random_state=seed,stratify=y)
        xf,yf=x[train],y[train];xt,yt=x[test],y[test]
        n=len(train); budgets=[n,round(n*.5),round(n*.2),round(n*.05)]
        dense,ds=select(lib,xf,yf,budgets[-1],True)
        stream,ss=select(lib,xf,yf,budgets[-1],False)
        assert np.array_equal(dense,stream)
        for b in budgets:
            ids=keep(n,stream,b); assert len(np.unique(yf[ids]))==10
            r=route(lib,xf[ids],yf[ids],xt,repeats=3)
            rows.append({"seed":seed,"budget":b,"fraction":b/n,"accuracy":float(np.mean(r[0]==yt)),**r[3]})
        # Distinct setup: fit 0..7, tune on unknown digit 8 only, never see digit 9 until test.
        known=train[y[train]<8]; f,cal=train_test_split(known,test_size=.25,random_state=seed+100,stratify=y[known])
        ucal=train[y[train]==8]; known_test=test[y[test]<8]
        u8=test[y[test]==8]; u9=np.flatnonzero(y==9)
        # 20% fixed active budget independently of prior test, no threshold fitting on test.
        sel,_=select(lib,x[f],y[f],round(len(f)*.2),False,1);ids=f[keep(len(f),sel,round(len(f)*.2))]
        kr=route(lib,x[ids],y[ids],x[cal]); ur=route(lib,x[ids],y[ids],x[ucal])
        g=gate_cal(kr,y[cal],ur)
        checks={}
        for name,ix in (("known_test",known_test),("unknown8_test",u8),("unknown9_never_tuned",u9)):
            result=route(lib,x[ids],y[ids],x[ix])
            checks[name]={"gated":metrics(result,y[ix],g),"unconditional":metrics(result,y[ix],(65535,0))}
        gates.append({"seed":seed,"calibration_gate":g,"known_cal":metrics(kr,y[cal],g),
                      "unknown8_cal":metrics(ur,y[ucal],g),"test":checks})
        print(seed,"dense",round(ds["ms_median"],2),"stream",round(ss["ms_median"],2),
              "workspace",ds["workspace_bytes"],ss["workspace_bytes"],"gate",g,flush=True)
        rows[-1]["selector_dense"]=ds;rows[-1]["selector_stream"]=ss
    report={"scope":"Digits 8x8; no LLM, physical phone, tool execution, energy or peak RSS measurement.",
        "hardware":platform.machine(),"system":platform.system(),"python":platform.python_version(),
        "numpy":np.__version__,"sklearn":sklearn.__version__,
        "compiler":subprocess.check_output([a.cc,"--version"],text=True).splitlines()[0],
        "tests":{"tiny_brute_force":"pass","workspace_cap_mode_selection":"pass","dense_stream_exact_deletions_all_splits":"pass","route_numpy_equivalence":"pass"},
        "seeds":[13,37,71],"selector_timing":"median 3 calls, allocation and construction included",
        "route_timing":"per call p50/p95 incl ctypes boundary, warm; no input encoding or archive/LLM",
        "rows":rows,"gate_protocol":"fit digit 0..7, 25% calibration plus digit 8 calibration. Threshold grid seeks max known coverage with <=1% accepted known error and <=5% unknown8 acceptance on calibration. Fixed 20% fit prototypes; digit 9 never used to fit/tune. Test known/unknown8/unknown9 separately. Splits overlap.",
        "gates":gates}
    with a.out.open("x") as f:json.dump(report,f,indent=2)
if __name__=="__main__":main()
