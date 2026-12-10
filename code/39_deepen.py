
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base/"output"/"analytic.csv")

def notch(p,f,a,b,cut=10):
    v=df[f"AUXU{f}K{p}"]-np.maximum(df[f"AUXU{a}K{p}"],df[f"AUXU{b}K{p}"])
    return (v>=cut).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"]=notch(p,4,2,8); df[f"n6_{p}"]=notch(p,6,4,8)
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"]=np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))

# low-frequency PTA (0.5,1 kHz) better ear
def pta2(p):
    x=df[[f"AUXU500{p}",f"AUXU1K1{p}"]]
    return x.mean(axis=1).where(x.notna().all(axis=1))
df["lf_r"],df["lf_l"]=pta2("R"),pta2("L")
df["lf_better"]=df[["lf_r","lf_l"]].min(axis=1)
df["lf_hl"]=np.where(df["lf_better"]>=25,1,np.where(df["lf_better"].notna(),0,np.nan))
# better-ear 4 kHz threshold
df["thr4_better"]=df[["AUXU4KR","AUXU4KL"]].min(axis=1)

df["strata"]=df["cycle"].astype(str)+"_"+df["SDMVSTRA"].astype(int).astype(str)
df["psu"]=df["strata"]+"_"+df["SDMVPSU"].astype(int).astype(str)
df["w4"]=df["WTMEC2YR"]/2

w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["very"]=(w.expo=="very_loud").astype(float); w["loud"]=(w.expo=="loud_only").astype(float)
w["any_noise"]=(w.expo!="none").astype(float)
race=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
w["dur"]=np.where(w.expo=="very_loud",w["dur_very"],np.where(w.expo=="loud_only",w["dur_loud"],np.nan))
w["dur"]=w["dur"].where(w["dur"].between(1,7))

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

def svy_linear(d,y,xcols):
    d=d.dropna(subset=[y]+xcols).copy()
    X=sm.add_constant(d[xcols].astype(float),has_constant="add"); yv=d[y].astype(float); ww=d["w4"].astype(float)
    fit=sm.WLS(yv,X,weights=ww).fit()
    u=X.values*(ww.values*fit.resid.values)[:,None]
    V,dfd=design_var(d,u); XtWX=X.values.T@(X.values*ww.values[:,None]); inv=np.linalg.pinv(XtWX)
    Var=inv@V@inv; se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    return pd.DataFrame({"beta":fit.params.values,"lo":fit.params.values-t*se,"hi":fit.params.values+t*se,"p":2*(1-stats.t.cdf(np.abs(fit.params.values/se),dfd))},index=X.columns), len(d)

print("== low-frequency PTA (negative control) ==")
for out in ["lf_hl"]:
    res,n=svy_logit(w,out,["very","loud"]+cov)
    print(out,"N",n); print(res.loc[["very","loud"]].round(3).to_string())

print("\n== continuous 4-kHz threshold (dB, better ear) ==")
res,n=svy_linear(w,"thr4_better",["very","loud"]+cov)
print("N",n); print(res.loc[["very","loud"]].round(2).to_string())

print("\n== joint intensity-duration ==")
w["expdur"]=np.nan
w.loc[w.expo=="loud_only", "expdur"]=np.where(w.loc[w.expo=="loud_only","dur"]>=5, "loud_long", "loud_short")
w.loc[w.expo=="very_loud", "expdur"]=np.where(w.loc[w.expo=="very_loud","dur"]>=5, "very_long", "very_short")
w.loc[w.expo=="none","expdur"]="none"
for k in ["loud_short","loud_long","very_short","very_long"]:
    w["ed_"+k]=(w["expdur"]==k).astype(float)
res,n=svy_logit(w,"n4_any",["ed_loud_short","ed_loud_long","ed_very_short","ed_very_long"]+cov)
print("N",n); print(res.loc[[c for c in res.index if c.startswith("ed_")]].round(3).to_string())

print("\n== sex interaction (4k notch, any noise) ==")
w["noise_female"]=w["any_noise"]*w["female"]
res,n=svy_logit(w,"n4_any",["any_noise","female","noise_female"]+ [c for c in cov if c not in ["female"]])
print("interaction p", round(res.loc["noise_female","p"],4), "OR", round(res.loc["noise_female","OR"],3))

def evalue(orv):
    if orv<=1: return 1.0
    return orv + np.sqrt(orv*(orv-1))
print("\nE-value OR 1.54:", round(evalue(1.54),2), "CI 1.28:", round(evalue(1.28),2))

pd.DataFrame({"note":["lf_hl","thr4","joint","sex_int","evalue"]}).to_csv(base/"output"/"deepen_notes.csv",index=False)
