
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
    df[f"n4_{p}"]=notch(p,4,2,8); df[f"n6_{p}"]=notch(p,6,4,8)
df["n4_any"]=np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"]=np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))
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

def svy_fit(d,y,xcols):
    d=d.dropna(subset=[y]+xcols).copy()
    X=sm.add_constant(d[xcols].astype(float),has_constant="add"); yv=d[y].astype(float); ww=d["w4"].astype(float)
    fit=sm.GLM(yv,X,family=sm.families.Binomial(),var_weights=ww).fit()
    p=fit.fittedvalues.values; W=ww.values*p*(1-p); Xv=X.values; inv=np.linalg.pinv(Xv.T@(Xv*W[:,None]))
    u=Xv*(ww.values*(yv.values-p))[:,None]; V,dfd=design_var(d,u); Var=inv@V@inv
    return pd.Series(fit.params.values,index=X.columns), pd.DataFrame(Var,index=X.columns,columns=X.columns), len(d), dfd

# HPD descriptive
hpd=w["hpd"].copy()
w["hpd_use"]=np.where(hpd.isin([1,2,3,4]),1,np.where(hpd==5,0,np.nan))
print("HPD use among exposed (weighted %):")
for e in ["loud_only","very_loud"]:
    g=w[(w.expo==e)&w.hpd_use.notna()]
    print(" ",e,round(np.average(g.hpd_use,weights=g.w4)*100,1),"n",len(g))

# age categories
w["age_cat"]=pd.cut(w.RIDAGEYR,bins=[19,29,39,49,59,69],labels=["20-29","30-39","40-49","50-59","60-69"])
age_d=pd.get_dummies(w.age_cat,prefix="age",drop_first=True,dtype=float).astype(float); w=pd.concat([w,age_d],axis=1)
cov_agecat=[c for c in cov if c!="RIDAGEYR"]+list(age_d.columns)
res,var,n,dfd=svy_fit(w,"n4_any",["very","loud"]+cov_agecat)
ci=(res["very"]-stats.t.ppf(0.975,dfd)*np.sqrt(var.loc["very","very"]),res["very"]+stats.t.ppf(0.975,dfd)*np.sqrt(var.loc["very","very"]))
print("\nage-category model very OR",round(np.exp(res["very"]),3),round(np.exp(ci[0]),3),round(np.exp(ci[1]),3),"N",n)

# duration midpoint
w["dur"]=np.where(w.expo=="very_loud",w.dur_very,np.where(w.expo=="loud_only",w.dur_loud,np.nan))
w["dur"]=w["dur"].where(w["dur"].between(1,7))
mid={1:0.125,2:0.583,3:1.5,4:3.5,5:7,6:12,7:20}
w["dur_years"]=w["dur"].map(mid)
sub=w[w.dur_years.notna()].copy()
res,var,n,dfd=svy_fit(sub,"n4_any",["dur_years"]+["RIDAGEYR","female"]+list(race.columns)+["educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"])
b=res["dur_years"]; se=np.sqrt(var.loc["dur_years","dur_years"]); t=stats.t.ppf(0.975,dfd)
print("\nduration per 10 years OR",round(np.exp(b*10),3),round(np.exp((b-t*se)*10),3),round(np.exp((b+t*se)*10),3),"N",n)

# cycle interaction
w["cycle15"]=(w.cycle.astype(str)=="2015").astype(float)
w["very_x_cycle"]=w.very*w.cycle15; w["loud_x_cycle"]=w.loud*w.cycle15
res,var,n,dfd=svy_fit(w,"n4_any",["very","loud","cycle15","very_x_cycle","loud_x_cycle"]+cov)
for k in ["very_x_cycle","loud_x_cycle"]:
    b=res[k]; se=np.sqrt(var.loc[k,k]); p=2*(1-stats.t.cdf(abs(b/se),dfd))
    print("cycle interaction",k,"p",round(p,3))
