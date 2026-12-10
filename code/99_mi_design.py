
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

base=Path(__file__).resolve().parents[1]
df=pd.read_csv(base/"output"/"analytic.csv")
def notch(p,f,a,b):
    v=df[f"AUXU{f}K{p}"]-np.maximum(df[f"AUXU{a}K{p}"],df[f"AUXU{b}K{p}"])
    return (v>=10).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"]=notch(p,4,2,8)
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["strata"]=df.cycle.astype(str)+"_"+df.SDMVSTRA.astype(int).astype(str)
df["psu"]=df["strata"]+"_"+df.SDMVPSU.astype(int).astype(str)
df["w4"]=df.WTMEC2YR/2
w=df[df.pta_complete & df.expo.isin(["none","loud_only","very_loud"])].copy()
w["very"]=(w.expo=="very_loud").astype(float); w["loud"]=(w.expo=="loud_only").astype(float)
w["strata_num"]=pd.factorize(w["strata"])[0]; w["psu_num"]=pd.factorize(w["psu"])[0]
race=pd.get_dummies(w["race"],prefix="race",drop_first=True,dtype=float).astype(float); w=pd.concat([w,race],axis=1)
cov=["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
cols=["very","loud","n4_any","RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise","strata_num","psu_num","w4"]
X=w[cols].astype(float).copy()

def design_var(d,scores):
    sc=pd.DataFrame(scores,index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=np.zeros((sc.shape[1]-2, sc.shape[1]-2)); dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0); V+=n/(n-1)*(M-mean).T@(M-mean)
    return V,dfd

def fit(d):
    d=d.dropna(subset=["n4_any"]+cov).copy()
    Xd=sm.add_constant(d[["very","loud"]+cov].astype(float),has_constant="add")
    yv=d["n4_any"].astype(float); ww=d["w4"].astype(float)
    f=sm.GLM(yv,Xd,family=sm.families.Binomial(),var_weights=ww).fit()
    p=f.fittedvalues.values; W=ww.values*p*(1-p); XV=Xd.values; inv=np.linalg.pinv(XV.T@(XV*W[:,None]))
    u=XV*(ww.values*(yv.values-p))[:,None]; V,dfd=design_var(d,u); Var=pd.DataFrame(inv@V@inv,index=Xd.columns,columns=Xd.columns)
    return f.params["very"], f.params["loud"], Var.loc["very","very"], Var.loc["loud","loud"], len(d)

bet=[]; var=[]; ns=[]
imp=IterativeImputer(max_iter=15, sample_posterior=True, random_state=20261210)
M=20
for m in range(M):
    arr=imp.fit_transform(X)
    d=w.copy()
    for j,c in enumerate(cols):
        d[c]=arr[:,j]
    # clean categoricals
    d["educ"]=d["educ"].clip(1,5).round(); d["smoke"]=d["smoke"].round().clip(0,1)
    d["current_smoke"]=d["current_smoke"].round().clip(0,1); d["diabetes"]=d["diabetes"].round().clip(0,1)
    d["firearm"]=d["firearm"].round().clip(0,1); d["offwork_noise"]=d["offwork_noise"].round().clip(0,1)
    d["pir"]=d["pir"].clip(0,5); d["bmi"]=d["bmi"].clip(12,70)
    bv,bl,vv,vl,n=fit(d); bet.append((bv,bl)); var.append((vv,vl)); ns.append(n)

bet=np.array(bet); var=np.array(var); m=len(bet)
print("M",m,"N per imputation",ns[:3])
for i,name in enumerate(["very","loud"]):
    b=bet[:,i]; W=var[:,i].mean(); B=b.var(ddof=1); T=W+(1+1/m)*B
    df=(m-1)*(1+W/((1+1/m)*B))**2; t=stats.t.ppf(0.975,df)
    OR=np.exp(b.mean()); lo=np.exp(b.mean()-t*np.sqrt(T)); hi=np.exp(b.mean()+t*np.sqrt(T))
    print(name,"MI OR",round(OR,3),"CI",round(lo,3),round(hi,3),"df",round(df,1))