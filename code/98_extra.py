
import pandas as pd, numpy as np, statsmodels.api as sm, patsy
from scipy import stats
from pathlib import Path
base=Path(__file__).resolve().parents[1]
df=pd.read_csv(base/"output"/"analytic.csv"); df["cycle"]=df["cycle"].astype(str)
def notch(p,f,a,b):
    v=df[f"AUXU{f}K{p}"]-np.maximum(df[f"AUXU{a}K{p}"],df[f"AUXU{b}K{p}"])
    return (v>=10).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"]=notch(p,4,2,8)
    df[f"n346_{p}"]=((df[[f"AUXU3K{p}",f"AUXU4K{p}",f"AUXU6K{p}"]].max(axis=1)-df[[f"AUXU1K1{p}",f"AUXU2K{p}"]].min(axis=1))>=10).astype(float).where(df[[f"AUXU3K{p}",f"AUXU4K{p}",f"AUXU6K{p}",f"AUXU1K1{p}",f"AUXU2K{p}"]].notna().all(axis=1))
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n346_any"]=np.where((df.n346_R==1)|(df.n346_L==1),1,np.where(df.n346_R.notna()&df.n346_L.notna(),0,np.nan))
df["strata"]=df.cycle+"_"+df.SDMVSTRA.astype(int).astype(str); df["psu"]=df["strata"]+"_"+df.SDMVPSU.astype(int).astype(str)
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
def svy(d,y,xcols):
    d=d.dropna(subset=[y]+xcols).copy()
    X=sm.add_constant(d[xcols].astype(float),has_constant="add"); yv=d[y].astype(float); ww=d.w4.astype(float)
    f=sm.GLM(yv,X,family=sm.families.Binomial(),var_weights=ww).fit()
    p=f.fittedvalues.values; W=ww.values*p*(1-p); XV=X.values; inv=np.linalg.pinv(XV.T@(XV*W[:,None]))
    u=XV*(ww.values*(yv.values-p))[:,None]; V,dfd=design_var(d,u); Var=pd.DataFrame(inv@V@inv,index=X.columns,columns=X.columns)
    return f.params, Var, len(d), dfd
def OR(params,Var,term,dfd,per=1):
    b=params[term]; se=np.sqrt(Var.loc[term,term]); t=stats.t.ppf(0.975,dfd)
    return np.exp(b*per),np.exp((b-t*se)*per),np.exp((b+t*se)*per)

# B5 age spline
B=patsy.dmatrix("bs(RIDAGEYR, df=4, include_intercept=False)",w,return_type="dataframe")
w2=pd.concat([w,B],axis=1)
c5=["female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]+list(B.columns)
p5,v5,n5,d5=svy(w2,"n4_any",["very","loud"]+c5)
print("B5 age spline very",tuple(round(x,3) for x in OR(p5,v5,"very",d5)),"loud",tuple(round(x,3) for x in OR(p5,v5,"loud",d5)),"N",n5)

# B6 cumulative
w["dur"]=np.where(w.expo=="very_loud",w.dur_very,np.where(w.expo=="loud_only",w.dur_loud,np.nan))
w["dur"]=w["dur"].where(w["dur"].between(1,7))
mid={1:0.125,2:0.583,3:1.5,4:3.5,5:7,6:12,7:20}
w["dur_years"]=w["dur"].map(mid); w["intensity"]=np.where(w.expo=="very_loud",2,np.where(w.expo=="loud_only",1,np.nan))
w["cum"]=w.intensity*w.dur_years
sub=w[w.cum.notna()].copy()
p6,v6,n6,d6=svy(sub,"n4_any",["cum"]+cov)
print("B6 cumulative per 10 unit-years",tuple(round(x,3) for x in OR(p6,v6,"cum",d6,10)),"N",n6)

# B7 3-4-6 notch
p7,v7,n7,d7=svy(w,"n346_any",["very","loud"]+cov)
print("B7 3-4-6 very",tuple(round(x,3) for x in OR(p7,v7,"very",d7)),"loud",tuple(round(x,3) for x in OR(p7,v7,"loud",d7)),"N",n7)

# B10 dust 2011 only
ocq=pd.read_sas(base/"data"/"OCQ_G.XPT",format="xport")
dcols=[c for c in ["OCQ510","OCQ530","OCQ550","OCQ570"] if c in ocq.columns]
print("dust cols",dcols)
ocq["dust_any"]=np.where((ocq[dcols]==1).any(axis=1),1,np.where((ocq[dcols]==2).any(axis=1),0,np.nan))
w=w.merge(ocq[["SEQN","dust_any"]],on="SEQN",how="left")
sub=w[w.cycle=="2011"].copy()
p10,v10,n10,d10=svy(sub,"n4_any",["very","loud","dust_any"]+cov)
print("B10 dust very",tuple(round(x,3) for x in OR(p10,v10,"very",d10)),"loud",tuple(round(x,3) for x in OR(p10,v10,"loud",d10)),"N",n10)

# B11 HPD among exposed
w["hpd_use"]=np.where(w.hpd.isin([1,2,3,4]),1,np.where(w.hpd==5,0,np.nan))
sub=w[w.expo.isin(["loud_only","very_loud"])].copy()
p11,v11,n11,d11=svy(sub,"n4_any",["very","hpd_use"]+cov)
print("B11 HPD very vs loud",tuple(round(x,3) for x in OR(p11,v11,"very",d11)),"hpd",tuple(round(x,3) for x in OR(p11,v11,"hpd_use",d11)),"N",n11)

# B12 tinnitus
w["tinnitus"]=np.where(w.AUQ191==1,1,np.where(w.AUQ191==2,0,np.nan))
p12,v12,n12,d12=svy(w,"tinnitus",["very","loud"]+cov)
print("B12 tinnitus very",tuple(round(x,3) for x in OR(p12,v12,"very",d12)),"loud",tuple(round(x,3) for x in OR(p12,v12,"loud",d12)),"N",n12)
