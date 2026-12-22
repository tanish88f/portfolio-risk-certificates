"""ROUTE 2, THE HONEST DIFFICULTY KNOB.

Previous cuts hit the oracle because the certificate always had ample power.
Shrink the honest evaluation fold until the interval half-width is comparable to
the true gain -- that is where a filter actually has to discriminate, and where
real deployments sit (short regime samples).
"""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from p6tpt import fixed_weight_diversification_gain_certificate

RNG=20260822; p=30
def gmv(S,sh=0.3):
    B=(1-sh)*S+sh*np.diag(np.diag(S))
    w=np.linalg.solve(B,np.ones(p)); w=np.maximum(w/w.sum(),0.0); return w/w.sum()

REPS=300
print("Weak factor (beta sd^2 = 0.015) so the true gain is small; sweep n_eval.\n")
print(f"{'n_eval':>7} {'mean gain':>10} {'mean width':>11} {'gain/width':>11} "
      f"{'certified':>10} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'vs accept':>10} {'vs oracle':>10}")
for ne in (40, 60, 100, 175, 300, 600):
    rows=[];widths=[]
    for r in range(REPS):
        rng=np.random.default_rng(RNG+19_000_000+ne*7919+r)
        # half the origins have a weak real factor, half are pure noise
        if r%2==0:
            beta=rng.normal(1.0,0.35,size=p)*np.sqrt(0.015)
            Sig=np.outer(beta,beta)+np.diag(rng.uniform(0.02,0.10,size=p))
        else:
            Sig=np.diag(rng.uniform(0.02,0.10,size=p))
        L=np.linalg.cholesky(Sig)
        xf=rng.normal(size=(50,p))@L.T; xe=rng.normal(size=(ne,p))@L.T
        w=gmv(np.cov(xf,rowvar=False)); v=np.full(p,1.0/p)
        g=float(v@Sig@v-w@Sig@w)
        c=fixed_weight_diversification_gain_certificate(
            xe,w,v,weights_data_independent=True,dependence_policy_validated=True,
            contract_fingerprint="a"*64)
        widths.append(c.error_bound)
        rows.append((g,bool(c.diversification_certified),float(w@Sig@w),float(v@Sig@v)))
    tp=sum(1 for g,c,_,_ in rows if g>0 and c); fp=sum(1 for g,c,_,_ in rows if g<=0 and c)
    fn=sum(1 for g,c,_,_ in rows if g>0 and not c); tn=sum(1 for g,c,_,_ in rows if g<=0 and not c)
    acc=np.mean([vw for _,_,vw,_ in rows])
    filt=np.mean([vw if c else vv for _,c,vw,vv in rows])
    orc=np.mean([min(vw,vv) for _,_,vw,vv in rows])
    mg=np.mean([g for g,_,_,_ in rows]); mw=np.mean(widths)
    print(f"{ne:>7} {mg:>10.5f} {mw:>11.5f} {mg/mw:>11.2f} "
          f"{np.mean([c for _,c,_,_ in rows]):>9.0%} {tp:>4} {fp:>4} {fn:>4} {tn:>4} "
          f"{(filt-acc)/acc:>9.2%} {(filt-orc)/orc:>9.2%}")

print("\nFP = fake gain allowed (what the tool exists to stop).")
print("FN = real gain refused (opportunity cost of the tool).")
print("'vs oracle' > 0 means the filter is leaving value on the table.")
