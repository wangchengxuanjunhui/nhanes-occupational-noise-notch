
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
from sklearn.linear_model import LogisticRegression
base=Path(__file__).resolve().parents[1]
def rd(n): return pd.read_sas(base/"data"/f"{n}.XPT",format="xport")
def pack(demo,aux,auq,cycle):
    d=demo[["SEQN","WTMEC2YR","SDMVSTRA","SDMVPSU","RIDAGEYR","RIAGENDR","RIDRETH1","DMDEDUC2","INDFMPIR"]].copy(); d["cycle"]=cycle
    a=aux[["SEQN","AUXU500R","AUXU1K1R","AUXU2KR","AUXU4KR","AUXU500L","AUXU1K1L","AUXU2KL","AUXU4KL"]].copy()
    q=auq[["SEQN"]].copy(); q["job"]=auq["AUQ330"] if cycle=="2011" else auq["AUQ331"]; q["very"]=auq["AUQ350"]
    return d.merge(a,on="SEQN",how="left").merge(q,on="SEQN",how="left")
df=pd.concat([pack(rd("DEMO_G"),rd("AUX_G"),rd("AUQ_G"),"2011"),pack(rd("DEMO_I"),rd("AUX_I"),rd("AUQ_I"),"2015")],ignore_index=True)
df["RIDAGEYR"]=pd.to_numeric(df["RIDAGEYR"],errors="coerce"); df=df[(df.RIDAGEYR>=20)&(df.RIDAGEYR<=69)].copy()
thr=["AUXU500R","AUXU1K1R","AUXU2KR","AUXU4KR","AUXU500L","AUXU1K1L","AUXU2KL","AUXU4KL"]
for c in thr: df[c]=pd.to_numeric(df[c],errors="coerce").where(lambda x:(x>=-10)&(x<=120))
df["pta_complete"]=df[thr].notna().all(axis=1)
df["expo"]=np.select([df.job.eq(2)|df.job.eq(3),df.job.eq(1)&df.very.eq(1),df.job.eq(1)&df.very.eq(2)],["none","very_loud","loud_only"],default="unknown")
df["included"]=df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])
df["female"]=(df.RIAGENDR==2).astype(float); df["cycle15"]=(df.cycle=="2015").astype(float)
race=pd.get_dummies(df.RIDRETH1,prefix="race",drop_first=True,dtype=float).astype(float); df=pd.concat([df,race],axis=1)
exp=pd.get_dummies(df.expo,prefix="expo",drop_first=True,dtype=float).astype(float); df=pd.concat([df,exp],axis=1)
cols=["RIDAGEYR","female"]+list(race.columns)+["DMDEDUC2","INDFMPIR"]+list(exp.columns)+["cycle15"]
dd=df.dropna(subset=cols).copy()
clf=LogisticRegression(max_iter=2000).fit(dd[cols],dd.included)
p=clf.predict_proba(dd[cols])[:,1]; print("p",round(p.min(),3),round(p.max(),3),"included",int(dd.included.sum()))
dd["p"]=np.clip(p,0.05,1); dd["ipw"]=dd.WTMEC2YR/dd.p
inc=dd[dd.included]

an=pd.read_csv(base/"output"/"analytic.csv"); an["cycle"]=an["cycle"].astype(str)
def notch(d,p):
    v=d[f"AUXU4K{p}"]-np.maximum(d[f"AUXU2K{p}"],d[f"AUXU8K{p}"])
    return (v>=10).astype(float).where(v.notna())
an["n4_R"],an["n4_L"]=notch(an,"R"),notch(an,"L")
an["n4_any"]=np.where((an.n4_R==1)|(an.n4_L==1),1,np.where(an.n4_R.notna()&an.n4_L.notna(),0,np.nan))
an["strata"]=an.cycle+"_"+an.SDMVSTRA.astype(int).astype(str); an["psu"]=an["strata"]+"_"+an.SDMVPSU.astype(int).astype(str)
w=an[an.pta_complete & an.expo.isin(["none","loud_only","very_loud"])].copy()
w=w.merge(inc[["SEQN","ipw"]],on="SEQN",how="left")
print("missing ipw",w.ipw.isna().sum(),"weight mean",round(w.ipw.mean(),0))
w["very"]=(w.expo=="very_loud").astype(float); w["loud"]=(w.expo=="loud_only").astype(float)
race2=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race2],axis=1)
cov=["RIDAGEYR","female"]+list(race2.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
def design_var(d,scores):
    sc=pd.DataFrame(scores,index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((sc.shape[1]-2,sc.shape[1]-2)); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    return V,dfd
def fit(d):
    d=d.dropna(subset=["n4_any","very","loud"]+cov+["ipw"]).copy()
    X=sm.add_constant(d[["very","loud"]+cov].astype(float),has_constant="add"); y=d.n4_any.astype(float); ww=d.ipw.astype(float)
    f=sm.GLM(y,X,family=sm.families.Binomial(),var_weights=ww).fit()
    pp=f.fittedvalues.values; W=ww.values*pp*(1-pp); XV=X.values; inv=np.linalg.pinv(XV.T@(XV*W[:,None]))
    u=XV*(ww.values*(y.values-pp))[:,None]; V,dfd=design_var(d,u); Var=inv@V@inv; se=np.sqrt(np.diag(Var)); t=stats.t.ppf(0.975,dfd)
    for k in ["very","loud"]:
        b=f.params[k]; i=list(X.columns).index(k); print(k,round(np.exp(b),3),round(np.exp(b-t*se[i]),3),round(np.exp(b+t*se[i]),3))
    print("N",len(d))
fit(w)
