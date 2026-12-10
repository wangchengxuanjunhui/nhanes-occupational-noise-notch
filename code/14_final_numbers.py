
import pandas as pd, numpy as np
from scipy import stats
from pathlib import Path
base = Path(__file__).resolve().parents[1]
df = pd.read_csv(base/"output"/"analytic.csv")
def notch(p, f, a, b, cut=10):
    v = df[f"AUXU{f}K{p}"] - np.maximum(df[f"AUXU{a}K{p}"], df[f"AUXU{b}K{p}"])
    return (v>=cut).astype(float).where(v.notna())
for p in ["R","L"]:
    df[f"n4_{p}"] = notch(p,4,2,8); df[f"n6_{p}"] = notch(p,6,4,8)
df["n4_any"] = np.where((df.n4_R==1)|(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n4_both"] = np.where((df.n4_R==1)&(df.n4_L==1),1,np.where(df.n4_R.notna()&df.n4_L.notna(),0,np.nan))
df["n6_any"] = np.where((df.n6_R==1)|(df.n6_L==1),1,np.where(df.n6_R.notna()&df.n6_L.notna(),0,np.nan))
df["strata"] = df["cycle"].astype(str)+"_"+df["SDMVSTRA"].astype(int).astype(str)
df["psu"] = df["strata"]+"_"+df["SDMVPSU"].astype(int).astype(str)
df["w4"] = df["WTMEC2YR"]/2
work = df[df["pta_complete"] & df["expo"].isin(["none","loud_only","very_loud"])].copy()

print("FLOW")
print("NHANES 2011-2016 aged 20-69: 9444")
print("complete audiometry: 8113")
print("audiometry + exposure known:", len(work))
print("complete-case full model (4k):", int(work.dropna(subset=["n4_any","RIDAGEYR","female","race","educ","pir","smoke","current_smoke","diabetes","bmi","firearm","offwork_noise"]).shape[0]))

vars_ = {"Age":"RIDAGEYR","Female":"female","Race/ethnicity":"race","Education":"educ","Income-to-poverty ratio":"pir",
 "Smoking":"current_smoke","Diabetes":"diabetes","BMI":"bmi","Firearm use":"firearm","Non-occupational noise":"offwork_noise",
 "4-kHz notch":"n4_any","Bilateral 4-kHz notch":"n4_both","6-kHz notch":"n6_any","PTA4 >=25 dB":"hearing_loss"}
rows=[]
for lab,col in vars_.items():
    miss=int(work[col].isna().sum()); rows.append({"variable":lab,"missing_n":miss,"missing_pct":round(miss/len(work)*100,1)})
mt=pd.DataFrame(rows); mt.to_csv(base/"output"/"tableS1_missing.csv",index=False,encoding="utf-8-sig")
print("\nMISSING\n",mt.to_string(index=False))

def svy_prop(d,y):
    d2=d[[y,"w4","strata","psu"]].dropna().copy(); w=d2["w4"].values; yv=d2[y].values
    p=np.sum(w*yv)/np.sum(w); z=w*(yv-p)/np.sum(w)
    sc=pd.DataFrame({"z":z}); sc["strata"]=d2["strata"].values; sc["psu"]=d2["psu"].values
    U=sc.groupby(["strata","psu"]).sum(); V=0; dfd=0
    for h,g in U.groupby(level=0):
        n=len(g); dfd+=n-1
        if n<2: continue
        V += n/(n-1)*np.sum((g["z"].values-g["z"].mean())**2)
    return p, np.sqrt(V), dfd

rows=[]
for out in ["n4_any","n4_both","n6_any","hearing_loss"]:
    ps={}
    for e in ["none","loud_only","very_loud"]:
        p,se,dfd=svy_prop(work[work.expo==e],out); ps[e]=(p,se)
    for e in ["loud_only","very_loud"]:
        diff=(ps[e][0]-ps["none"][0])*100; se=np.sqrt(ps[e][1]**2+ps["none"][1]**2)*100
        t=stats.t.ppf(0.975,dfd)
        rows.append({"outcome":out,"contrast":e+" vs none","diff_pct":round(diff,1),"lo":round(diff-t*se,1),"hi":round(diff+t*se,1)})
rd=pd.DataFrame(rows); rd.to_csv(base/"output"/"risk_differences.csv",index=False,encoding="utf-8-sig")
print("\nRISK DIFFERENCES\n",rd.to_string(index=False))
