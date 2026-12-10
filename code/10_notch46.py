
import pandas as pd, numpy as np, statsmodels.api as sm
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base / "output" / "analytic.csv")
def nk(freq, lo, hi):
    v = df[f"AUXU{freq}{''}" ] if False else None
    return None
# explicit
def notch(p, f, a, b):
    v = df[f"AUXU{f}K{p}"] - np.maximum(df[f"AUXU{a}K{p}"], df[f"AUXU{b}K{p}"])
    return (v >= 10).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"] = notch(p, 4, 2, 8)
    df[f"n6_{p}"] = notch(p, 6, 4, 8)
df["n4_any"] = np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"] = np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))
df["n46_any"] = np.where((df.n4_any==1)|(df.n6_any==1),1,np.where(df.n4_any.notna()&df.n6_any.notna(),0,np.nan))

an = df[df["pta_complete"] & df["expo"].isin(["none","loud_only","very_loud"])].copy()
def wp(g,col):
    x=g[[col,"w4"]].dropna(); return np.average(x[col],weights=x["w4"])*100 if len(x) else np.nan
print("Weighted prevalence:")
for e in ["none","loud_only","very_loud"]:
    g=an[an.expo==e]
    print(f"  {e:9s} n={len(g):4d} n4={wp(g,'n4_any'):5.1f}% n6={wp(g,'n6_any'):5.1f}% n46={wp(g,'n46_any'):5.1f}%")

an["noise"]=(an.expo!="none").astype(float)
race=pd.get_dummies(an.race,prefix="race",drop_first=True,dtype=float).astype(float)
full=["RIDAGEYR","female","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
for out in ["n4_any","n6_any","n46_any"]:
    cc=an[an[out].notna()].copy()
    X=pd.concat([cc[["noise"]],race.loc[cc.index],cc[full].astype(float)],axis=1).dropna()
    cc=cc.loc[X.index]; X=sm.add_constant(X)
    f=sm.Logit(cc[out].astype(float),X).fit(disp=0,maxiter=200); ci=f.conf_int()
    print(f"{out} binary full N={len(cc)} OR={np.exp(f.params['noise']):.3f} ({np.exp(ci.loc['noise',0]):.3f}-{np.exp(ci.loc['noise',1]):.3f}) p={f.pvalues['noise']:.4f}")
