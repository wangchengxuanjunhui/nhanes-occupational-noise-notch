
import pandas as pd, numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[1]
df=pd.read_csv(base/"output"/"analytic.csv")
def notch(p):
    v=df[f"AUXU4K{p}"]-np.maximum(df[f"AUXU2K{p}"],df[f"AUXU8K{p}"])
    return (v>=10).astype(float).where(v.notna())
df["n4_R"],df["n4_L"]=notch("R"),notch("L")
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["any"]=(w.expo!="none").astype(int); w["very"]=(w.expo=="very_loud").astype(int)
cov=["RIDAGEYR","female","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise","race"]
cc=w.dropna(subset=["n4_any","any"]+cov).copy()
print("N",len(cc))

def obs2x2(d,exp):
    a=((d[exp]==1)&(d.n4_any==1)).sum(); b=((d[exp]==1)&(d.n4_any==0)).sum()
    c=((d[exp]==0)&(d.n4_any==1)).sum(); dd=((d[exp]==0)&(d.n4_any==0)).sum()
    return np.array([[a,b],[c,dd]],dtype=float)
def corr_or(O,se,sp):
    P=np.array([[se,1-sp],[1-se,sp]])
    if abs(np.linalg.det(P))<1e-9: return np.nan,None
    T=np.linalg.inv(P)@O
    if (T<0).any(): return np.nan,T
    or_=(T[0,0]*T[1,1])/(T[0,1]*T[1,0])
    return or_,T
for exp in ["any","very"]:
    O=obs2x2(cc,exp)
    print("\n",exp,"observed 2x2\n",O)
    obs_or=(O[0,0]*O[1,1])/(O[0,1]*O[1,0])
    print("observed OR",round(obs_or,3))
    for se,sp in [(0.9,0.95),(0.8,0.9),(0.7,0.85),(0.6,0.8),(0.5,0.7)]:
        or_,T=corr_or(O,se,sp)
        print(f"Se={se} Sp={sp}: corrected OR {or_ if np.isnan(or_) else round(or_,3)}", "T", None if T is None else np.round(T,1).tolist())

# probabilistic
rng=np.random.default_rng(20261210)
for exp in ["any"]:
    O=obs2x2(cc,exp); ors=[]
    for _ in range(10000):
        se=rng.beta(16,4); sp=rng.beta(18,2)
        or_,T=corr_or(O,se,sp)
        if not np.isnan(or_) and or_>0: ors.append(or_)
    ors=np.array(ors)
    print("\nprobabilistic any: median",round(np.median(ors),3),"95%",round(np.percentile(ors,2.5),3),round(np.percentile(ors,97.5),3),"n",len(ors))
