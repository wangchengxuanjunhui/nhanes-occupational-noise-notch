
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base/"output"/"analytic.csv")
def notch(p,f,a,b,cut=10):
    v=df[f"AUXU{f}K{p}"]-np.maximum(df[f"AUXU{a}K{p}"],df[f"AUXU{b}K{p}"])
    return (v>=cut).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"]=notch(p,4,2,8)
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["strata"]=df["cycle"].astype(str)+"_"+df["SDMVSTRA"].astype(int).astype(str)
df["psu"]=df["strata"]+"_"+df["SDMVPSU"].astype(int).astype(str)
df["w4"]=df["WTMEC2YR"]/2
w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["dur"]=np.where(w.expo=="very_loud",w["dur_very"],np.where(w.expo=="loud_only",w["dur_loud"],np.nan))
w["dur"]=w["dur"].where(w["dur"].between(1,7))
w["expdur"]="none"
w.loc[(w.expo=="loud_only")&(w.dur<5),"expdur"]="loud_short"
w.loc[(w.expo=="loud_only")&(w.dur>=5),"expdur"]="loud_long"
w.loc[(w.expo=="very_loud")&(w.dur<5),"expdur"]="very_short"
w.loc[(w.expo=="very_loud")&(w.dur>=5),"expdur"]="very_long"
race=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
for k in ["loud_short","loud_long","very_short","very_long"]:
    w["ed_"+k]=(w["expdur"]==k).astype(float)

def design_var(d,scores):
    sc=pd.DataFrame(scores,index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((sc.shape[1]-2,sc.shape[1]-2)); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    return V,dfd
def svy_logit(d,y,xcols):
    d=d.dropna(subset=[y]+xcols).copy()
    X=sm.add_constant(d[xcols].astype(float),has_constant="add"); yv=d[y].astype(float); ww=d["w4"].astype(float)
    fit=sm.GLM(yv,X,family=sm.families.Binomial(),var_weights=ww).fit()
    p=fit.fittedvalues.values; W=ww.values*p*(1-p); Xv=X.values; inv=np.linalg.pinv(Xv.T@(Xv*W[:,None]))
    u=Xv*(ww.values*(yv.values-p))[:,None]
    V,dfd=design_var(d,u); Var=inv@V@inv; se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    return pd.DataFrame({"OR":np.exp(fit.params.values),"lo":np.exp(fit.params.values-t*se),"hi":np.exp(fit.params.values+t*se),"p":2*(1-stats.t.cdf(np.abs(fit.params.values/se),dfd))},index=X.columns), len(d)

res,n=svy_logit(w,"n4_any",["ed_loud_short","ed_loud_long","ed_very_short","ed_very_long"]+cov)
print("joint N",n); print(res.loc[[c for c in res.index if c.startswith("ed_")]].round(3).to_string())

w["any_noise"]=(w.expo!="none").astype(float); w["noise_female"]=w["any_noise"]*w["female"]
res,n=svy_logit(w,"n4_any",["any_noise","female","noise_female"]+[c for c in cov if c!="female"])
print("sex interaction p", round(res.loc["noise_female","p"],4), "OR", round(res.loc["noise_female","OR"],3), "N",n)
