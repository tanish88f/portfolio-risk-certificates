"""CLEAN SEPARATION of rho from N.

With total c-days T and run count J both fixed, and every L_j >= h:
    N = sum(L_j - h + 1) = T - J(h-1)   -- pinned, INDEPENDENT of the distribution
but rho depends on the SPREAD of run lengths (long runs overlap more).

So: same total days, same run count, same raw N, DIFFERENT rho.
Any error difference is attributable to rho alone.
"""
import sys, zlib
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from p6tpt import fixed_weight_variance_certificate, gaussian_overlap_covariance_ratio, horizon_window_count

def _stable_seed(*parts) -> int:
    """Deterministic across processes; builtin hash() is not (PYTHONHASHSEED)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000


RNG=20260822; h=21; T=1200; J=10

def garch_path(n,a,b,omega,rng,s2):
    s2v=np.empty(n); x=np.empty(n); s2v[0]=s2
    x[0]=np.sqrt(s2v[0])*rng.normal()
    for i in range(1,n):
        s2v[i]=omega+a*x[i-1]**2+b*s2v[i-1]; x[i]=np.sqrt(s2v[i])*rng.normal()
    return x,s2v[-1]

def build(rng,runs,gap=30):
    xs=[];lab=[];s2=1.0
    for L in runs:
        x,s2=garch_path(L,0.10,0.85,0.05*(1-0.95),rng,s2); xs.append(x); lab+=[1]*L
        x,s2=garch_path(gap,0.05,0.90,0.01*(1-0.95),rng,s2); xs.append(x); lab+=[0]*gap
    return np.concatenate(xs),np.array(lab)

def stay(x,lab):
    W=[];n=len(lab);i=0
    while i<n:
        if lab[i]!=1: i+=1; continue
        j=i
        while j<n and lab[j]==1: j+=1
        for s in range(i,j-h+1): W.append(x[s:s+h].sum())
        i=j
    return np.array(W)

# all have J=10 runs, sum=1200, every run >= h=21
profiles={
 "uniform      10x120":      [120]*10,
 "mild spread":              [200,180,160,140,120,100,90,80,70,60],
 "strong spread":            [400,250,150,100,70,55,50,45,42,38],
 "extreme  2 long + 8 short":[400,400,60,60,60,60,60,40,30,30],
}
print(f"T={T} c-days, J={J} runs, h={h}.  N is pinned at T-J(h-1) = {T-J*(h-1)}\n")
print(f"{'profile':>28} {'raw N':>6} {'rho':>9} {'m':>7} {'med rel err':>12} {'coverage':>9}")

tr=np.random.default_rng(88_000_002)
xt,labt=build(tr,[120]*800)
truth=float(np.mean(stay(xt,labt)**2))

REPS=700; rows=[]
for name,runs in profiles.items():
    assert sum(runs)==T and len(runs)==J and min(runs)>=h, name
    errs=[];covs=[]
    for r in range(REPS):
        rng=np.random.default_rng(RNG+11_000_000+_stable_seed(name)%99991+r)
        x,lab=build(rng,runs)
        W=stay(x,lab)
        if len(W)<8: continue
        c=fixed_weight_variance_certificate(W[:,None],np.array([1.0]),weights_data_independent=True)
        errs.append(abs(c.variance_estimate-truth)/truth)
        covs.append(c.lower_variance<=truth<=c.upper_variance)
    N=horizon_window_count(runs,h); rho=gaussian_overlap_covariance_ratio(runs,h).rho
    rows.append((name,N,rho,rho*N,float(np.median(errs)),float(np.mean(covs)),len(errs)))
    print(f"{name:>28} {N:>6} {rho:>9.5f} {rho*N:>7.1f} "
          f"{np.median(errs):>12.1%} {np.mean(covs):>9.1%}")

print(f"\ntarget = {truth:.4f}")
Ns={r[1] for r in rows}
print(f"raw N identical across profiles: {len(Ns)==1}  (values {Ns})")
ms=[r[3] for r in rows]; es=[r[4] for r in rows]
print(f"m varies {min(ms):.1f} -> {max(ms):.1f} ({max(ms)/min(ms):.2f}x) at IDENTICAL N")
print(f"median rel err varies {min(es):.1%} -> {max(es):.1%}")
from scipy import stats as st
print(f"Spearman corr(m, err) at fixed N = {st.spearmanr(ms,es).statistic:+.3f}")
print("\nN cannot explain any of this variation -- it is constant by construction.")
print("So a nonzero corr(m,err) here is attributable to rho alone.")
