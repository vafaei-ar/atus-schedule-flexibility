# Schedule flexibility and unmet need for time off among workers with and without paid leave

This repository contains analysis code and aggregate results for the 2017–2018 and 2024–2025 American Time Use Survey Leave and Job Flexibilities Modules. Download the [public survey files](https://www.bls.gov/tus/data.htm) and preserve the directory structure. Supply the official BLS ZIPs under bls in the extraction directory. Use Python with numpy, pandas, scipy, statsmodels and patsy. Keep the raw files zipped.

- lvresp-1718.zip, lvwgts-1718.zip, lvresp-2425.zip, lvwgts-2425.zip
- atusresp_2017.zip and atusrost_2017.zip
- atusresp-YYYY.zip and atusrost-YYYY.zip for 2018, 2024 and 2025
- atuscps-0325.zip

Run from the project root in a Bash shell.

```sh
export OPENBLAS_NUM_THREADS=1
cd analysis
for wave in 1718 2425
do
  python reviewer_sensitivity.py ../bls --wave "$wave" > "reasons_$wave.txt"
done
python expanded_models.py ../bls > expanded_results.txt
python verify_expanded.py ../bls > verification.txt
cd revision
python sample.py ../../bls
python checks.py ../../bls > checks.txt
```

Table 1 comes from sample.csv. Table 2 uses Ridge0.08 and Illness in checks.csv. Table 3 and S1, S2 and S5 use the reviewer sensitivity logs. Table S3 uses expanded_estimates.csv. Table S4 uses Weekly and Ridge rows in checks.csv. Exclude diagnostic PaidOnly and rows flagged for separation. Figure data and reference estimates are supplied in expected for comparison. No respondent data or author declarations are included.
