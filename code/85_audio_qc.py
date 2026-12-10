
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
base=Path(__file__).resolve().parents[1]
df=pd.read_csv(base/"output"/"analytic.csv")
df["cycle"]=df["cycle"].astype(str)
def rd(n): return pd.read_sas(base/"data"/f"{n}.XPT",format="xport")
auxg=rd("AUX_G")[["SEQN","AUQ010","AUQ020","AUQ030","AUQ040","AUAEXSTS"]].copy(); auxg["cycle"]="2011"
auxi=rd("AUX_I")[["SEQN","AUQ010","AUQ020","AUQ030","AUQ040","AUAEXSTS"]].copy(); auxi["cycle"]="2015"
aux=pd.concat([auxg,auxi],ignore_index=True)
df=df.merge(aux,on=["SEQN","cycle"],how="left",suffixes=("","_aux"))
# if AUAEXSTS exists twice, keep original; use _aux for QC
for c in ["AUQ010","AUQ020","AUQ030","AUQ040"]:
    print(c, df[c].value_counts(dropna=False).head(5).to_dict())
print("AUAEXSTS_aux", df["AUAEXSTS_aux"].value_counts(dropna=False).to_dict() if "AUAEXSTS_aux" in df else "none")
df["recent_noise"]=np.where(df.AUQ030==1,1,np.where(df.AUQ030==2,0,np.nan))
df["ear_problem"]=np.where((df.AUQ010==1)|(df.AUQ020==1),1,np.where(df.AUQ010.isin([1,2])&df.AUQ020.isin([1,2]),0,np.nan))
print("recent noise %", round(df.recent_noise.mean()*100,1), "ear problem %", round(df.ear_problem.mean()*100,1))

def notch(p):
    v=df[f"AUXU4K{p}"]-np.maximum(df[f"AUXU2K{p}"],df[f"AUXU8K{p}"])
    return (v>=10).astype(float).where(v.notna())
df["n4_R"],df["n4_L"]=notch("R"),notch("L")
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["strata"]=df.cycle.astype(str)+"_"+df.SDMVSTRA.astype(int).astype(str)
df["psu"]=df["strata"]+"_"+df.SDMVPSU.astype(int).astype(str)
df["w4"]=df.WTMEC2YR/2
w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["very"]=(w.expo=="very_loud").astype(float); w["loud"]=(w.expo=="loud_only").astype(float)
race=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]

def design_var(d,scores):
    sc=pd.DataFrame(scores,index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((sc.shape[1]-2,sc.shape[1]-2)); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    return V,dfd
def fit(d):
    d=d.dropna(subset=["n4_any","very","loud"]+cov).copy()
    X=sm.add_constant(d[["very","loud"]+cov].astype(float),has_constant="add"); y=d.n4_any.astype(float); ww=d.w4.astype(float)
    f=sm.GLM(y,X,family=sm.families.Binomial(),var_weights=ww).fit()
    p=f.fittedvalues.values; W=ww.values*p*(1-p); XV=X.values; inv=np.linalg.pinv(XV.T@(XV*W[:,None]))
    u=XV*(ww.values*(y.values-p))[:,None]; V,dfd=design_var(d,u); Var=inv@V@inv
    se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    out={}
    for k in ["very","loud"]:
        b=f.params[k]; i=list(X.columns).index(k)
        out[k]=(np.exp(b),np.exp(b-t*se[i]),np.exp(b+t*se[i]))
    return out,len(d)

print("\nmain", fit(w)[0], fit(w)[1])
for label,d in [("exclude recent noise",w[w.recent_noise!=1]),("exclude ear problem",w[w.ear_problem!=1]),("AUAEXSTS=1",w[w.AUAEXSTS==1])]:
    print(label, fit(d)[0], fit(d)[1]);
