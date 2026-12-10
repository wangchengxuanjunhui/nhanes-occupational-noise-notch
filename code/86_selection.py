
import pandas as pd, numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[1]
def rd(n): return pd.read_sas(base/"data"/f"{n}.XPT",format="xport")
def pack(demo,aux,auq,cycle):
    d=demo[["SEQN","WTMEC2YR","SDMVSTRA","SDMVPSU","RIDAGEYR","RIAGENDR","RIDRETH1","DMDEDUC2","INDFMPIR"]].copy()
    d["cycle"]=cycle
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
print("20-69",len(df),"included",int(df.included.sum()),"excluded",int((~df.included).sum()))
def wmean(d,c):
    x=d[[c,"WTMEC2YR"]].dropna(); return np.average(x[c],weights=x.WTMEC2YR)
def wprop(d,c,v):
    x=d[[c,"WTMEC2YR"]].dropna(); return np.average((x[c]==v).astype(float),weights=x.WTMEC2YR)*100
for lab,d in [("included",df[df.included]),("excluded",df[~df.included])]:
    print(lab,"N",len(d),"age",round(wmean(d,"RIDAGEYR"),1),"female",round(wprop(d,"RIAGENDR",2),1),
          "white",round(wprop(d,"RIDRETH1",3),1),"college",round(wprop(d,"DMDEDUC2",5),1),
          "pir",round(wmean(d,"INDFMPIR"),2))
    print("  expo", {k: round((d.expo==k).mean()*100,1) for k in ["none","loud_only","very_loud","unknown"]})
