
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base / "output" / "analytic.csv")

def notch(p, f, a, b, cut=10):
    v = df[f"AUXU{f}K{p}"] - np.maximum(df[f"AUXU{a}K{p}"], df[f"AUXU{b}K{p}"])
    return (v >= cut).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"] = notch(p,4,2,8)
    df[f"n6_{p}"] = notch(p,6,4,8)
    df[f"n4b_{p}"] = notch(p,4,2,8,15)
df["n4_any"] = np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n4_both"] = np.where((df.n4_R==1)&(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"] = np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))
df["n4b_any"] = np.where((df.n4b_R==1)|(df.n4b_L==1),1,np.where(df.n4b_R.notna()&df.n4b_L.notna(),0,np.nan))
df["dur"] = np.where(df["expo"]=="very_loud", df["dur_very"], np.where(df["expo"]=="loud_only", df["dur_loud"], np.nan))
df["dur"] = df["dur"].where(df["dur"].between(1,7))
df["strata"] = df["cycle"].astype(str) + "_" + df["SDMVSTRA"].astype(int).astype(str)
df["psu"] = df["strata"] + "_" + df["SDMVPSU"].astype(int).astype(str)
df["w4"] = df["WTMEC2YR"] / 2.0

work = df[df["pta_complete"] & df["expo"].isin(["none","loud_only","very_loud"])].copy()
work["expo"] = pd.Categorical(work["expo"], categories=["none","loud_only","very_loud"])
work["expo_very_loud"]=(work["expo"]=="very_loud").astype(float)
work["expo_loud_only"]=(work["expo"]=="loud_only").astype(float)
race_d = pd.get_dummies(work["race"], prefix="race", drop_first=True, dtype=float).astype(float)
work = pd.concat([work, race_d], axis=1)
cov_age=["RIDAGEYR","female"]; cov_full=["RIDAGEYR","female","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
cov_age_race=cov_age+list(race_d.columns); cov_full_race=cov_full+list(race_d.columns)

def design_var(d, scores):
    sc = pd.DataFrame(scores, index=d.index); sc["strata"]=d["strata"].values; sc["psu"]=d["psu"].values
    U = sc.groupby(["strata","psu"]).sum()
    V = np.zeros((sc.shape[1]-2, sc.shape[1]-2))
    dfd = 0
    for h, g in U.groupby(level=0):
        n=len(g); dfd += n-1
        if n<2: continue
        M=g.values; mean=M.mean(axis=0)
        V += n/(n-1) * (M-mean).T @ (M-mean)
    return V, dfd

def svy_logit(d, y, xcols):
    d = d.dropna(subset=[y]+xcols).copy()
    X = sm.add_constant(d[xcols].astype(float), has_constant="add")
    yv=d[y].astype(float); w=d["w4"].astype(float)
    fit=sm.GLM(yv,X,family=sm.families.Binomial(),var_weights=w).fit()
    p=fit.fittedvalues.values; W=w.values*p*(1-p); Xv=X.values
    XWX=Xv.T@(Xv*W[:,None]); inv=np.linalg.pinv(XWX)
    u=Xv*(w.values*(yv.values-p))[:,None]
    V,dfd=design_var(d,u); Var=inv@V@inv; se=np.sqrt(np.diag(Var))
    tcrit=stats.t.ppf(0.975, dfd)
    res=pd.DataFrame({"OR":np.exp(fit.params.values),"lo":np.exp(fit.params.values-tcrit*se),
                      "hi":np.exp(fit.params.values+tcrit*se),"p":2*(1-stats.t.cdf(np.abs(fit.params.values/se),dfd))},index=X.columns)
    return res, len(d)

def svy_prop(d,y):
    d2=d[[y,"w4","strata","psu"]].dropna().copy(); w=d2["w4"].values; yv=d2[y].values
    p=np.sum(w*yv)/np.sum(w)
    z=w*(yv-p)/np.sum(w)
    sc=pd.DataFrame({"z":z}); sc["strata"]=d2["strata"].values; sc["psu"]=d2["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=0; dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        V += n/(n-1)*np.sum((g["z"].values-g["z"].mean())**2)
    se=np.sqrt(V); tcrit=stats.t.ppf(0.975,dfd)
    return p*100,(p-tcrit*se)*100,(p+tcrit*se)*100

# ---- Table 1 ----
rows=[]
def wmean(d,col):
    x=d[[col,"w4"]].dropna(); return np.average(x[col],weights=x["w4"])
def wprop(d,col,val):
    x=d[[col,"w4"]].dropna(); return np.average((x[col]==val).astype(float),weights=x["w4"])*100
groups=[("Overall",work)]+[(e,work[work.expo==e]) for e in ["none","loud_only","very_loud"]]
for name,g in groups:
    rows.append({"group":name,"n":len(g),"age":round(wmean(g,"RIDAGEYR"),1),"female%":round(wprop(g,"female",1),1),
      "white%":round(wprop(g,"race",3),1),"college%":round(wprop(g,"educ",5),1),"pir":round(wmean(g,"pir"),2),
      "smoke%":round(wprop(g,"current_smoke",1),1),"diabetes%":round(wprop(g,"diabetes",1),1),
      "bmi":round(wmean(g,"bmi"),1),"firearm%":round(wprop(g,"firearm",1),1),"offwork%":round(wprop(g,"offwork_noise",1),1),
      "n4%":round(wprop(g,"n4_any",1),1),"n4both%":round(wprop(g,"n4_both",1),1),
      "n6%":round(wprop(g,"n6_any",1),1),"pta4%":round(wprop(g,"hearing_loss",1),1)})
t1=pd.DataFrame(rows); t1.to_csv(base/"output"/"table1.csv",index=False,encoding="utf-8-sig")
print(t1.to_string(index=False))

# ---- model table ----
specs=[("4k notch (any ear)","n4_any"),("4k notch (both ears)","n4_both"),("4k notch (15 dB)","n4b_any"),
       ("6k notch (any ear)","n6_any"),("PTA4 >=25 dB","hearing_loss")]
mrows=[]
for label,out in specs:
    for adj,xc in [("Crude",["expo_very_loud","expo_loud_only"]),
                   ("Age/sex/race",["expo_very_loud","expo_loud_only"]+cov_age_race),
                   ("Fully adjusted",["expo_very_loud","expo_loud_only"]+cov_full_race)]:
        res,n=svy_logit(work,out,xc)
        for e in ["expo_very_loud","expo_loud_only"]:
            mrows.append({"outcome":label,"adjust":adj,"exposure":e.replace("expo_",""),
                          "OR":round(res.loc[e,"OR"],3),"lo":round(res.loc[e,"lo"],3),"hi":round(res.loc[e,"hi"],3),
                          "p":round(res.loc[e,"p"],4),"N":n})
mt=pd.DataFrame(mrows); mt.to_csv(base/"output"/"models.csv",index=False,encoding="utf-8-sig")
print("\nModels saved", mt.shape)

# ---- Figure 1 ----
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
fig,axes=plt.subplots(1,2,figsize=(10,4.2))
ax=axes[0]
x=np.arange(3); width=0.26
for i,(lab,col,color) in enumerate([("4-kHz notch","n4_any","#1b4965"),("6-kHz notch","n6_any","#62b6cb"),("PTA4 >=25 dB","hearing_loss","#ca6702")]):
    vals=[]; los=[]; his=[]
    for e in ["none","loud_only","very_loud"]:
        p,lo,hi=svy_prop(work[work.expo==e],col); vals.append(p); los.append(p-lo); his.append(hi-p)
    ax.bar(x+(i-1)*width,vals,width,label=lab,color=color,yerr=[los,his],capsize=2)
ax.set_xticks(x); ax.set_xticklabels(["None","Loud only","Very loud"],rotation=0)
ax.set_ylabel("Weighted prevalence (%)"); ax.set_title("A. By exposure intensity",loc="left",fontsize=10)
ax.legend(frameon=False,fontsize=8); ax.set_ylim(0,36)

ax=axes[1]
dlab=["<3 mo","3-11 mo","1-2 y","3-4 y","5-9 y","10-14 y","15+ y"]
vals=[]; los=[]; his=[]; ns=[]
for d in range(1,8):
    p,lo,hi=svy_prop(work[work.dur==d],"n4_any"); vals.append(p); los.append(p-lo); his.append(hi-p); ns.append(int(work[work.dur==d]["n4_any"].notna().sum()))
ax.errorbar(range(1,8),vals,yerr=[los,his],marker="o",color="#1b4965",capsize=3)
ax.set_xticks(range(1,8)); ax.set_xticklabels(dlab,rotation=45,ha="right")
ax.set_ylabel("4-kHz notch prevalence (%)"); ax.set_title("B. By exposure duration (exposed only)",loc="left",fontsize=10)
ax.set_ylim(0,35)
plt.tight_layout(); plt.savefig(base/"output"/"fig1_prevalence.png",dpi=300); plt.close()

# ---- Figure 2 forest ----
fig,ax=plt.subplots(figsize=(7,3.8))
order=["4k notch (any ear)","4k notch (both ears)","4k notch (15 dB)","6k notch (any ear)","PTA4 >=25 dB"]
ys=np.arange(len(order))[::-1]
for e,off,mar,col in [("very_loud",0.15,"o","#1b4965"),("loud_only",-0.15,"s","#ca6702")]:
    sub=mt[(mt.adjust=="Fully adjusted")&(mt.exposure==e)]
    vals=[sub[sub.outcome==o]["OR"].values[0] for o in order]
    los=[sub[sub.outcome==o]["lo"].values[0] for o in order]
    his=[sub[sub.outcome==o]["hi"].values[0] for o in order]
    ax.errorbar(vals,ys+off,xerr=[np.array(vals)-np.array(los),np.array(his)-np.array(vals)],fmt=mar,color=col,capsize=3,label=("Very loud" if e=="very_loud" else "Loud only"))
ax.axvline(1,color="grey",lw=0.8,ls="--")
ax.set_xscale("log"); ax.set_yticks(ys); ax.set_yticklabels(order,fontsize=9)
ax.set_xlabel("Adjusted odds ratio (95% CI)"); ax.legend(frameon=False,fontsize=8,loc="lower right")
plt.tight_layout(); plt.savefig(base/"output"/"fig2_forest.png",dpi=300); plt.close()
print("figures saved")
