"""DECISIVE SCOPING PROBE for the B+C pivot.

Question: under regime-dependent volatility clustering, does RUN-AWARENESS buy
coverage that a dependence-robust method already gets without it?

If run-aware ~= run-blind, the run clock earns nothing and B+C collapses to
'we implemented Robust H-CLUB'. Better to learn that in 3 minutes than after
building it.

Three interval procedures for a FIXED honest w at h=21:
  A  naive HAC, run-blind          (current engine, no segment_ids)
  B  naive HAC, run-aware          (segment_ids = episode id)
  C  circular block bootstrap, run-blind
  D  block bootstrap, run-aware    (blocks confined within episodes)
"""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from p6tpt import fixed_weight_variance_certificate

RNG = 20260822

def garch_path(n, a, b, omega, rng, s2_init):
    s2 = np.empty(n); x = np.empty(n); s2[0] = s2_init
    x[0] = np.sqrt(s2[0])*rng.normal()
    for i in range(1, n):
        s2[i] = omega + a*x[i-1]**2 + b*s2[i-1]
        x[i] = np.sqrt(s2[i])*rng.normal()
    return x, s2[-1]

def simulate(rng, n_runs=60, mean_run=50.0, mean_gap=30.0, p=1):
    """Regime-dependent GARCH: stress regime is more persistent AND higher vol."""
    xs=[]; eps=[]; lab=[]
    s2=1.0; ep=0
    for _ in range(n_runs):
        L=max(5,int(rng.geometric(1/mean_run)))
        x,s2 = garch_path(L, 0.10, 0.85, 0.05*(1-0.10-0.85)/0.05, rng, s2)  # stress
        xs.append(x); eps += [ep]*L; lab += [1]*L; ep+=1
        G=max(5,int(rng.geometric(1/mean_gap)))
        x,s2 = garch_path(G, 0.05, 0.90, 0.01*(1-0.05-0.90)/0.01, rng, s2)  # calm
        xs.append(x); eps += [ep]*G; lab += [0]*G; ep+=1
    return np.concatenate(xs), np.array(eps), np.array(lab)

def stay_windows(x, lab, eps, h):
    """h-sums inside runs of state 1, with their episode id."""
    W=[]; E=[]
    n=len(lab); i=0
    while i<n:
        if lab[i]!=1: i+=1; continue
        j=i
        while j<n and lab[j]==1: j+=1
        for s in range(i, j-h+1):
            W.append(x[s:s+h].sum()); E.append(eps[i])
        i=j
    return np.array(W), np.array(E)

def block_boot_ci(vals, groups, run_aware, rng, B=400, level=0.95):
    """Percentile bootstrap for the 2nd moment. run_aware confines blocks to episodes."""
    n=len(vals); bl=max(2,int(round(n**(1/3)*2)))
    stats=np.empty(B)
    if run_aware:
        idx_by_g = [np.flatnonzero(groups==g) for g in np.unique(groups)]
    for b in range(B):
        if run_aware:
            picked=[]
            while len(picked)<n:
                g = idx_by_g[rng.integers(len(idx_by_g))]
                if len(g)==0: continue
                st = rng.integers(len(g))
                picked.extend(g[st:st+bl])
            take=np.array(picked[:n])
        else:
            starts=rng.integers(0,n,size=int(np.ceil(n/bl)))
            take=np.concatenate([(np.arange(s,s+bl)%n) for s in starts])[:n]
        stats[b]=np.mean(vals[take]**2)
    lo,hi=np.quantile(stats,[(1-level)/2,(1+level)/2])
    return lo,hi

REPS=400; h=21
cov={k:0 for k in "ABCD"}; width={k:[] for k in "ABCD"}
n_ok=0
for r in range(REPS):
    rng=np.random.default_rng(RNG+r)
    x,eps,lab = simulate(rng)
    W,E = stay_windows(x,lab,eps,h)
    if len(W)<50: continue
    # TRUE target: population 2nd moment of a stay window, by long simulation
    # (approximate with a very long independent draw)
    n_ok+=1
    truth_rng=np.random.default_rng(10_000_000+r)
    xt,epst,labt = simulate(truth_rng, n_runs=400)
    Wt,_ = stay_windows(xt,labt,epst,h)
    truth=float(np.mean(Wt**2))

    cA=fixed_weight_variance_certificate(W[:,None],np.array([1.0]),weights_data_independent=True)
    cB=fixed_weight_variance_certificate(W[:,None],np.array([1.0]),weights_data_independent=True,
                                         segment_ids=list(E))
    cov["A"]+= cA.lower_variance<=truth<=cA.upper_variance
    cov["B"]+= cB.lower_variance<=truth<=cB.upper_variance
    width["A"].append(cA.upper_variance-cA.lower_variance)
    width["B"].append(cB.upper_variance-cB.lower_variance)

    br=np.random.default_rng(RNG+500_000+r)
    lo,hi=block_boot_ci(W,E,False,br); cov["C"]+= lo<=truth<=hi; width["C"].append(hi-lo)
    lo,hi=block_boot_ci(W,E,True,br);  cov["D"]+= lo<=truth<=hi; width["D"].append(hi-lo)

names={"A":"HAC  run-blind","B":"HAC  run-AWARE","C":"boot run-blind","D":"boot run-AWARE"}
print(f"Regime-dependent GARCH, h={h}, nominal 95%, {n_ok} usable replicates\n")
print(f"{'procedure':>16} {'coverage':>9} {'mean width':>11}")
for k in "ABCD":
    print(f"{names[k]:>16} {cov[k]/n_ok:>9.1%} {np.mean(width[k]):>11.4f}")
print()
print(f"run-clock effect, HAC       : {(cov['B']-cov['A'])/n_ok:+.1%}")
print(f"run-clock effect, bootstrap : {(cov['D']-cov['C'])/n_ok:+.1%}")
print()
print("If both effects are ~0, the run clock adds nothing beyond dependence")
print("robustness and B+C's novelty claim must be revised immediately.")
