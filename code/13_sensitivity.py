
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base/"output"/"analytic.csv")
def notch(p):
    v = df[f"AUXU4K{p}"] - np.maximum(df[f"AUXU2K{p}"], df[f"AUXU8K{p}"])
    return (v>=10).astype(float).where(v.notna())
df["n4_R"], df["n4_L"] = notch("R"), notch("L")
df["n4_any"] = np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["strata"] = df["cycle"].astype(str)+"_"+df["SDMVSTRA"].astype(int).astype(str)
df["psu"] = df["strata"]+"_"+df["SDMVPSU"].astype(int).astype(str)
df["w4"] = df["WTMEC2YR"]/2
work = df[df["pta_complete"] & df["expo"].isin(["none","loud_only","very_loud"])].copy()
work["expo_very_loud"]=(work.expo=="very_loud").astype(float); work["expo_loud_only"]=(work.expo=="loud_only").astype(float)
race = pd.get_dummies(work["race"],prefix="race",drop_first=True,dtype=float).astype(float); work=pd.concat([work,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]

def svy_logit(d,y,xcols):
    d=d.dropna(subset=[y]+xcols).copy()
    X=sm.add_constant(d[xcols].astype(float),has_constant="add"); yv=d[y].astype(float); w=d["w4"].astype(float)
    fit=sm.GLM(yv,X,family=sm.families.Binomial(),var_weights=w).fit()
    p=fit.fittedvalues.values; W=w.values*p*(1-p); Xv=X.values; inv=np.linalg.pinv(Xv.T@(Xv*W[:,None]))
    u=Xv*(w.values*(yv.values-p))[:,None]
    sc=pd.DataFrame(u,index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((Xv.shape[1],Xv.shape[1])); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    Var=inv@V@inv; se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    res=pd.DataFrame({"OR":np.exp(fit.params.values),"lo":np.exp(fit.params.values-t*se),"hi":np.exp(fit.params.values+t*se),"p":2*(1-stats.t.cdf(np.abs(fit.params.values/se),dfd))},index=X.columns)
    return res,len(d)

scen=[]
for label,d in [
  ("All",work),("Age 20-44",work[work.RIDAGEYR<45]),("Age 45-69",work[work.RIDAGEYR>=45]),
  ("Exclude firearm users",work[work.firearm!=1]),("Exclude off-work noise",work[work.offwork_noise!=1]),
  ("2011-2012 only",work[work.cycle.astype(str)=="2011"]),("2015-2016 only",work[work.cycle.astype(str)=="2015"]),
]:
    res,n=svy_logit(d,"n4_any",["expo_very_loud","expo_loud_only"]+cov)
    scen.append({"scenario":label,"N":n,"OR_very":round(res.loc["expo_very_loud","OR"],2),
                 "lo":round(res.loc["expo_very_loud","lo"],2),"hi":round(res.loc["expo_very_loud","hi"],2),
                 "p":round(res.loc["expo_very_loud","p"],4),
                 "OR_loud":round(res.loc["expo_loud_only","OR"],2),
                 "lo2":round(res.loc["expo_loud_only","lo"],2),"hi2":round(res.loc["expo_loud_only","hi"],2)})
s=pd.DataFrame(scen); s.to_csv(base/"output"/"sensitivity.csv",index=False,encoding="utf-8-sig")
print(s.to_string(index=False))
