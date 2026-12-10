
import pandas as pd, numpy as np
from pathlib import Path
base = Path(__file__).resolve().parents[1]
data = base / "data"

def rd(n):
    return pd.read_sas(data / f"{n}.XPT", format="xport")

def clean_num(s):
    s = pd.to_numeric(s, errors="coerce")
    s = s.where(s > -100)          # tiny denormal = SAS missing
    return s

# ---------- load ----------
demo_g, aux_g, auq_g = rd("DEMO_G"), rd("AUX_G"), rd("AUQ_G")
demo_i, aux_i, auq_i = rd("DEMO_I"), rd("AUX_I"), rd("AUQ_I")
smq_g, diq_g, bmx_g, inq_g, mcq_g = rd("SMQ_G"), rd("DIQ_G"), rd("BMX_G"), rd("INQ_G"), rd("MCQ_G")
smq_i, diq_i, bmx_i, inq_i, mcq_i = rd("SMQ_I"), rd("DIQ_I"), rd("BMX_I"), rd("INQ_I"), rd("MCQ_I")

def pack(demo, aux, auq, smq, diq, bmx, inq, mcq, cycle):
    d = demo[["SEQN","WTMEC2YR","SDMVPSU","SDMVSTRA","RIDAGEYR","RIAGENDR","RIDRETH1","DMDEDUC2","INDFMPIR"]].copy()
    d["cycle"] = cycle
    a = aux[["SEQN","AUAEXSTS","AUXU500R","AUXU1K1R","AUXU2KR","AUXU3KR","AUXU4KR","AUXU6KR","AUXU8KR",
             "AUXU500L","AUXU1K1L","AUXU2KL","AUXU3KL","AUXU4KL","AUXU6KL","AUXU8KL"]].copy()
    q = auq[["SEQN","AUQ300","AUQ370","AUQ191"]].copy()
    q["job_noise"] = auq["AUQ330"] if cycle == "2011" else auq["AUQ331"]
    q["dur_loud"] = auq["AUQ340"]
    q["very_loud"] = auq["AUQ350"]
    q["dur_very"] = auq["AUQ360"] if cycle == "2011" else auq["AUQ361"]
    q["hpd"] = auq["AUQ380"] if cycle == "2011" else auq["AUQ381"]
    s = smq[["SEQN","SMQ020","SMQ040"]].copy()
    dd = diq[["SEQN","DIQ010"]].copy()
    b = bmx[["SEQN","BMXBMI"]].copy()
    inc = inq[["SEQN","INDFMPIR"]].copy() if "INDFMPIR" in inq.columns else inq[["SEQN"]].copy()
    m = mcq[["SEQN","MCQ160B","MCQ160F"]].copy()
    out = d.merge(a, on="SEQN", how="left").merge(q, on="SEQN", how="left") \
           .merge(s, on="SEQN", how="left").merge(dd, on="SEQN", how="left") \
           .merge(b, on="SEQN", how="left").merge(m, on="SEQN", how="left")
    return out

df = pd.concat([pack(demo_g,aux_g,auq_g,smq_g,diq_g,bmx_g,inq_g,mcq_g,"2011"),
                pack(demo_i,aux_i,auq_i,smq_i,diq_i,bmx_i,inq_i,mcq_i,"2015")], ignore_index=True)

# ---------- clean ----------
df["RIDAGEYR"] = clean_num(df["RIDAGEYR"]).round()
df = df[(df["RIDAGEYR"] >= 20) & (df["RIDAGEYR"] <= 69)].copy()

thr = [c for c in df.columns if c.startswith("AUXU")]
for c in thr:
    df[c] = clean_num(df[c]).where(lambda x: (x >= -10) & (x <= 120))

# better-ear PTA4
def pta(cols):
    x = df[cols]
    ok = x.notna().all(axis=1)
    return x.mean(axis=1).where(ok), ok
r_pta, r_ok = pta(["AUXU500R","AUXU1K1R","AUXU2KR","AUXU4KR"])
l_pta, l_ok = pta(["AUXU500L","AUXU1K1L","AUXU2KL","AUXU4KL"])
df["pta_right"], df["pta_left"] = r_pta, l_pta
df["pta_better"] = df[["pta_right","pta_left"]].min(axis=1)
df["pta_complete"] = r_ok & l_ok

df["hearing_loss"] = np.where(df["pta_better"] >= 25, 1, np.where(df["pta_better"].notna(), 0, np.nan))

# exposure 3-level
jn = df["job_noise"]
vl = df["very_loud"]
df["expo"] = np.select(
    [jn.eq(2) | jn.eq(3), jn.eq(1) & vl.eq(1), jn.eq(1) & vl.eq(2)],
    ["none", "very_loud", "loud_only"], default="unknown")

# covariates
df["female"] = (df["RIAGENDR"] == 2).astype(float)
df["race"] = df["RIDRETH1"]
df["educ"] = df["DMDEDUC2"].where(df["DMDEDUC2"].between(1,5))
df["pir"] = df["INDFMPIR"].clip(0,5)
df["smoke"] = np.select([df["SMQ020"].eq(2), df["SMQ020"].eq(1)], [0,1], default=np.nan)
df["current_smoke"] = np.where(df["smoke"] == 1, (df["SMQ040"].isin([1,2])).astype(float), 0)
df["current_smoke"] = df["current_smoke"].where(df["smoke"].notna())
df["diabetes"] = np.where(df["DIQ010"].eq(1), 1, np.where(df["DIQ010"].eq(2), 0, np.nan))
df["bmi"] = df["BMXBMI"].where((df["BMXBMI"] > 10) & (df["BMXBMI"] < 80))
df["firearm"] = np.where(df["AUQ300"].eq(1), 1, np.where(df["AUQ300"].eq(2), 0, np.nan))
df["offwork_noise"] = np.where(df["AUQ370"].eq(1), 1, np.where(df["AUQ370"].eq(2), 0, np.nan))
df["chd"] = np.where(df["MCQ160B"].eq(1), 1, np.where(df["MCQ160B"].eq(2), 0, np.nan))
df["stroke"] = np.where(df["MCQ160F"].eq(1), 1, np.where(df["MCQ160F"].eq(2), 0, np.nan))
df["w4"] = df["WTMEC2YR"] / 2.0

# ---------- report ----------
print("After age restriction:", df.shape)
print("Cycles:", df["cycle"].value_counts().to_dict())
print("Audiometry complete:", int(df["pta_complete"].sum()))
print("Exposure:\n", df["expo"].value_counts(dropna=False))
an = df[df["pta_complete"] & df["expo"].notna()].copy()
print("\nAnalytic N (complete PTA + exposure):", len(an))
print(an.groupby(["cycle","expo"]).size())

def wprev(g):
    return np.average(g["hearing_loss"], weights=g["w4"]) * 100 if len(g) and g["hearing_loss"].notna().any() else np.nan
print("\nHL prevalence by exposure (unweighted / weighted %):")
for e in ["none","loud_only","very_loud"]:
    g = an[an["expo"] == e]
    print(f"  {e:10s} n={len(g):4d}  unweighted={g['hearing_loss'].mean()*100:5.1f}%  weighted={wprev(g):5.1f}%")

print("\nAge/sex by exposure:")
print(an.groupby("expo")[["RIDAGEYR","female","bmi","pir"]].mean().round(2))

# quick logistic (unweighted, complete-case)
import statsmodels.api as sm
model_vars = ["RIDAGEYR","female","race","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]
cc = an.dropna(subset=["hearing_loss","expo"] + model_vars).copy()
X = pd.get_dummies(cc[["expo","race"]], columns=["expo","race"], drop_first=True, dtype=float)
X = pd.concat([X, cc[model_vars].astype(float)], axis=1)
X = sm.add_constant(X)
y = cc["hearing_loss"].astype(float)
fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
res = pd.DataFrame({"OR": np.exp(fit.params), "lo": np.exp(fit.conf_int()[0]), "hi": np.exp(fit.conf_int()[1]), "p": fit.pvalues})
print("\nLogistic (unweighted, complete-case) N=%d" % len(cc))
print(res.round(3).to_string())

an.to_csv(base / "output" / "analytic.csv", index=False, encoding="utf-8-sig")
print("\nsaved analytic.csv", an.shape)
