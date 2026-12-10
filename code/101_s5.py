
import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parents[1]
m=pd.read_csv(base/"output"/"models.csv")
m["label"]=m.apply(lambda r: f"{r.OR:.2f} ({r.lo:.2f}–{r.hi:.2f})",axis=1)
outcomes=["4k notch (any ear)","4k notch (both ears)","4k notch (15 dB)","6k notch (any ear)","PTA4 >=25 dB"]
nice=["4-kHz notch, any ear","4-kHz notch, both ears","4-kHz notch, 15-dB definition","6-kHz notch, any ear","PTA4 ≥25 dB"]
expos=["very_loud","loud_only"]; enice=["Very loud vs none","Loud only vs none"]
print("| Outcome | Exposure | Crude | Age, sex, race/ethnicity | Fully adjusted |")
print("|---|---|---|---|---|")
for o,no in zip(outcomes,nice):
    for e,ne in zip(expos,enice):
        vals=[]
        for a in ["Crude","Age/sex/race","Fully adjusted"]:
            row=m[(m.outcome==o)&(m.exposure==e)&(m.adjust==a)]
            vals.append(row.label.values[0] if len(row) else "—")
        print(f"| {no} | {ne} | {vals[0]} | {vals[1]} | {vals[2]} |")
