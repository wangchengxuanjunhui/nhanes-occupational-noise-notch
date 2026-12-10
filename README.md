# nhanes-occupational-noise-notch

Analysis code for:

**Occupational noise exposure and the 4-kHz audiometric notch in US adults: a cross-sectional analysis of NHANES 2011–2016**

Chengxuan Wang, School of Safety Engineering, China University of Mining and Technology.

## What this repository contains

- code/ — Python scripts for data assembly, outcome definitions, survey-weighted models, tables, figures, sensitivity analyses, and the bootstrap heterogeneity test.
- data/ — place the public NHANES XPT files here (not redistributed; see below).
- output/ — generated tables and figures (created by the scripts).

## Data sources

NHANES 2011–2012 and 2015–2016, public-use files from the National Center for Health Statistics:

- https://wwwn.cdc.gov/nchs/nhanes/
- 2011–2012: DEMO_G, AUX_G, AUQ_G, BMX_G, SMQ_G, DIQ_G, INQ_G, MCQ_G
- 2015–2016: DEMO_I, AUX_I, AUQ_I, BMX_I, SMQ_I, DIQ_I, INQ_I, MCQ_I

Download each XPT file into the data directory. Example URL pattern:

https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.XPT

The data are de-identified and publicly available; no restricted data are used.

## Key variables

- Occupational noise: AUQ330 (2011–2012) / AUQ331 (2015–2016), any job with loud noise at least 4 h/day, several days/week; AUQ350, very loud noise at work.
- Exposure duration: AUQ340 (loud noise), AUQ360 / AUQ361 (very loud noise).
- Audiometry: AUXU500R/L, AUXU1K1R/L, AUXU2KR/L, AUXU3KR/L, AUXU4KR/L, AUXU6KR/L, AUXU8KR/L.
- Outcomes: 4-kHz notch (4 kHz minus max of 2 and 8 kHz, at least 10 dB, either ear), 6-kHz notch, PTA4 at least 25 dB in the better ear.
- Survey design: WTMEC2YR, SDMVSTRA, SDMVPSU.

## Reproduce

Requirements: Python 3.11+ with pandas, numpy, scipy, statsmodels, matplotlib.

1. Download the NHANES files listed above into the data directory.
2. Create the output directory.
3. Run:

    python code/02_build.py
    python code/11_svy.py
    python code/12_figures_tables.py
    python code/13_sensitivity.py
    python code/14_final_numbers.py
    python code/26_boot.py

The script 02_build.py assembles output/analytic.csv. The remaining scripts use that file and write tables and figures to output/.

## Notes

- The analysis uses the 4-year examination weight (WTMEC2YR / 2), strata (SDMVSTRA), and PSUs (SDMVPSU); variance is estimated by Taylor linearization.
- The bootstrap heterogeneity test resamples PSUs within strata (500 replicates).
- The code is provided for reproducibility; paths are resolved relative to the repository root.

## License

MIT License. See LICENSE.

## Contact

Chengxuan Wang, 16263597@cumt.edu.cn, ORCID 0009-0002-9609-2968.
