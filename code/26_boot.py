
import pandas as pd, numpy as np, statsmodels.api as sm, time
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base/"output"/"analytic.csv")
def notch(p,f,a,b):
    v=df[f"AUXU{f}K{p}"]-np.maximum(df[f"AUXU{a}K{p}"],df[f"AUXU{b}K{p}"])
    return (v>=10).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"]=notch(p,4,2,8); df[f"n6_{p}"]=notch(p,6,4,8)
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"]=np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))
df["strata"]=df["cycle"].astype(str)+"_"+df["SDMVSTRA"].astype(int).astype(str)
df["psu"]=df["strata"]+"_"+df["SDMVPSU"].astype(int).astype(str)
df["w4"]=df["WTMEC2YR"]/2
w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["noise_any"]=(w.expo!="none").astype(float)
race=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
cols=["noise_any","n4_any","n6_any","hearing_loss"]+cov
cc=w.dropna(subset=cols).copy()
X=sm.add_constant(cc[["noise_any"]+cov].astype(float))

def svy_logit(d,y,xcols):
    d2=d.dropna(subset=[y]+xcols).copy()
    Xd=sm.add_constant(d2[xcols].astype(float),has_constant="add"); yv=d2[y].astype(float); ww=d2["w4"].astype(float)
    fit=sm.GLM(yv,Xd,family=sm.families.Binomial(),var_weights=ww).fit()
    p=fit.fittedvalues.values; W=ww.values*p*(1-p); Xv=Xd.values; inv=np.linalg.pinv(Xv.T@(Xv*W[:,None]))
    u=Xv*(ww.values*(yv.values-p))[:,None]
    sc=pd.DataFrame(u,index=d2.index); sc["strata"]=d2["strata"].values; sc["psu"]=d2["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((Xv.shape[1],Xv.shape[1])); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    Var=inv@V@inv; se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    return pd.DataFrame({"OR":np.exp(fit.params.values),"lo":np.exp(fit.params.values-t*se),"hi":np.exp(fit.params.values+t*se),"p":2*(1-stats.t.cdf(np.abs(fit.params.values/se),dfd))},index=Xd.columns), len(d2)

for out in ["n4_any","n6_any","hearing_loss"]:
    res,n=svy_logit(cc,out,["noise_any"]+cov)
    print(out,"OR",round(res.loc["noise_any","OR"],3),"CI",round(res.loc["noise_any","lo"],3),round(res.loc["noise_any","hi"],3),"p",round(res.loc["noise_any","p"],4))

rng=np.random.default_rng(20261210)
strat=cc.groupby("strata")["psu"].apply(lambda s: sorted(s.unique())).to_dict()
def boot_once():
    parts=[]
    for h,ps in strat.items():
        for p in rng.choice(ps,size=len(ps),replace=True):
            parts.append(cc[(cc.strata==h)&(cc.psu==p)])
    b=pd.concat(parts)
    Xb=sm.add_constant(b[["noise_any"]+cov].astype(float))
    out=[]
    for o in ["n4_any","n6_any","hearing_loss"]:
        f=sm.GLM(b[o].astype(float),Xb,family=sm.families.Binomial(),var_weights=b["w4"].astype(float)).fit()
        out.append(f.params["noise_any"])
    return out

t0=time.time(); B=500
boot=np.array([boot_once() for _ in range(B)])
print("boot sec",round(time.time()-t0,1), "B",B)
l4,l6,lp=boot[:,0],boot[:,1],boot[:,2]
for name,d in [("4k-6k",l4-l6),("4k-PTA",l4-lp)]:
    lo,hi=np.percentile(d,[2.5,97.5])
    p=2*min((d<=0).mean(),(d>=0).mean())
    print(name,"diff logOR mean",round(d.mean(),3),"95%CI",round(lo,3),round(hi,3),"p",round(p,4),"boot ORdiff",round(np.exp(d.mean()),2),round(np.exp(lo),2),round(np.exp(hi),2))

pd.DataFrame({"diff_4k_6k":l4-l6,"diff_4k_pta":l4-lp}).to_csv(base/"output"/"bootstrap_diffs.csv",index=False)
