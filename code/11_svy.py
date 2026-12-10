
import pandas as pd, numpy as np, statsmodels.api as sm
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base / "output" / "analytic.csv")

# ---------- outcomes ----------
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

# duration
df["dur"] = np.where(df["expo"]=="very_loud", df["dur_very"], np.where(df["expo"]=="loud_only", df["dur_loud"], np.nan))
df["dur"] = df["dur"].where(df["dur"].between(1,7))

# survey design
df["strata"] = df["cycle"].astype(str) + "_" + df["SDMVSTRA"].astype(int).astype(str)
df["psu"] = df["cycle"].astype(str) + "_" + df["SDMVSTRA"].astype(int).astype(str) + "_" + df["SDMVPSU"].astype(int).astype(str)
df["w4"] = df["WTMEC2YR"] / 2.0

work = df[df["pta_complete"] & df["expo"].isin(["none","loud_only","very_loud"])].copy()
print("N analytic:", len(work), "| PSUs:", work["psu"].nunique(), "| strata:", work["strata"].nunique())

def svy_logit(d, y, xcols):
    d = d.dropna(subset=[y]+xcols).copy()
    X = sm.add_constant(d[xcols].astype(float), has_constant="add")
    yv = d[y].astype(float); w = d["w4"].astype(float)
    fit = sm.GLM(yv, X, family=sm.families.Binomial(), var_weights=w).fit()
    p = fit.fittedvalues.values
    W = w.values * p * (1-p)
    Xv = X.values
    XWX = Xv.T @ (Xv * W[:,None])
    inv = np.linalg.pinv(XWX)
    u = Xv * (w.values*(yv.values-p))[:,None]
    sc = pd.DataFrame(u, index=d.index); sc["psu"]=d["psu"].values; sc["strata"]=d["strata"].values
    U = sc.groupby(["strata","psu"]).sum()
    V = np.zeros((Xv.shape[1], Xv.shape[1]))
    for h, g in U.groupby(level=0):
        n = len(g)
        if n < 2: continue
        M = g.values; mean = M.mean(axis=0)
        V += n/(n-1) * (M-mean).T @ (M-mean)
    Var = inv @ V @ inv
    se = np.sqrt(np.diag(Var))
    df_design = U.shape[0] - U.index.get_level_values(0).nunique()
    tcrit = stats.t.ppf(0.975, df_design)
    res = pd.DataFrame({"beta":fit.params.values, "OR":np.exp(fit.params.values),
                        "lo":np.exp(fit.params.values - tcrit*se), "hi":np.exp(fit.params.values + tcrit*se),
                        "p":2*(1-stats.t.cdf(np.abs(fit.params.values/se), df_design))}, index=X.columns)
    return res, len(d), df_design

def svy_prop(d, y):
    d = d[[y,"w4"]].dropna()
    w = d["w4"].values; yv = d[y].values
    p = np.sum(w*yv)/np.sum(w)
    z = w*(yv-p)/np.sum(w)
    sc = pd.DataFrame({"z":z}); sc["psu"]=d["psu"].values if "psu" in d.columns else None
    return p

# Table 1 (weighted) by exposure
def wmean(d, col):
    x = d[[col,"w4"]].dropna()
    return np.average(x[col], weights=x["w4"]) if len(x) else np.nan
def wprop(d, col, val):
    x = d[[col,"w4"]].dropna()
    return np.average((x[col]==val).astype(float), weights=x["w4"])*100 if len(x) else np.nan

print("\nTable 1 (weighted):")
rows=[]
for e in ["none","loud_only","very_loud"]:
    g=work[work.expo==e]
    rows.append({
        "group":e,"n":len(g),"age":round(wmean(g,"RIDAGEYR"),1),"female%":round(wprop(g,"female",1),1),
        "white%":round(wprop(g,"race",3),1),"college%":round(wprop(g,"educ",5),1),
        "pir":round(wmean(g,"pir"),2),"current_smoke%":round(wprop(g,"current_smoke",1),1),
        "diabetes%":round(wprop(g,"diabetes",1),1),"bmi":round(wmean(g,"bmi"),1),
        "firearm%":round(wprop(g,"firearm",1),1),"offwork%":round(wprop(g,"offwork_noise",1),1),
        "n4%":round(wprop(g,"n4_any",1),1),"n4both%":round(wprop(g,"n4_both",1),1),
        "n6%":round(wprop(g,"n6_any",1),1),"pta4%":round(wprop(g,"hearing_loss",1),1)})
print(pd.DataFrame(rows).to_string(index=False))

# models
X_expo = ["expo_very_loud","expo_loud_only"]
work["expo_very_loud"]=(work["expo"]=="very_loud").astype(float)
work["expo_loud_only"]=(work["expo"]=="loud_only").astype(float)
work["noise_any"]=(work["expo"]!="none").astype(float)
cov_age=["RIDAGEYR","female"]
cov_full=["RIDAGEYR","female","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
race_d = pd.get_dummies(work["race"], prefix="race", drop_first=True, dtype=float).astype(float)
work = pd.concat([work, race_d], axis=1)
cov_full_race = cov_full + list(race_d.columns)
cov_age_race = cov_age + list(race_d.columns)

specs = [
 ("4k any", "n4_any", ["expo_very_loud","expo_loud_only"]+cov_full_race),
 ("4k both", "n4_both", ["expo_very_loud","expo_loud_only"]+cov_full_race),
 ("4k any (15dB)", "n4b_any", ["expo_very_loud","expo_loud_only"]+cov_full_race),
 ("6k any", "n6_any", ["expo_very_loud","expo_loud_only"]+cov_full_race),
 ("PTA4 age/sex", "hearing_loss", ["expo_very_loud","expo_loud_only"]+cov_age_race),
 ("PTA4 full", "hearing_loss", ["expo_very_loud","expo_loud_only"]+cov_full_race),
]
for label,out,xc in specs:
    res,n,dfd = svy_logit(work,out,xc)
    keep=[i for i in res.index if i.startswith("expo_")]
    print(f"\n{label} | N={n} | design df={dfd}")
    print(res.loc[keep].round(3).to_string())

# duration among exposed
sub = work[work["dur"].notna()].copy()
for label,out in [("4k any","n4_any"),("4k both","n4_both")]:
    res,n,dfd = svy_logit(sub,out,["dur"]+cov_age_race)
    print(f"\nduration {label} | N={n} | OR/cat={np.exp(res.loc['dur','beta']):.3f} ({res.loc['dur','lo']:.3f}-{res.loc['dur','hi']:.3f}) p={res.loc['dur','p']:.4f}")
