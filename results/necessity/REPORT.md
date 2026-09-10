# Minimal GMM-necessity experiment

The experiment changes only the class-conditional reference pool: observed
training rows versus GMM-generated rows. Queries are held out from both.

## Design

- Dataset: UCI Rice (Cammeo and Osmancik), dataset 545
- Held-out accuracy: 0.9171
- Queries: 100
- GMM seeds: 42, 43, 44
- Samples per class: 1000
- Neighbors per class: 40

## Mean results

| Metric | Value |
|---|---:|
| GMM class consistency | 0.9333 |
| GMM out-of-bounds row rate | 0.0308 |
| Empirical-all predicted-class distance | 0.0235 |
| Empirical-matched predicted-class distance | 0.0265 |
| GMM predicted-class distance | 0.0275 |
| Coverage improvement versus all observations | -0.1726 |
| Coverage improvement versus size-matched observations | -0.0364 |
| Profile RMSE versus empirical-all | 0.0289 |
| Closest-class agreement versus empirical-all | 0.9867 |
| Empirical-all prediction recovery | 0.9700 |
| Empirical-matched prediction recovery | 0.9600 |
| GMM prediction recovery | 0.9567 |
| Models selecting the component limit | 1.0000 |

Positive coverage improvement means GMM neighborhoods are closer. The
size-matched baseline isolates representation quality; the all-observations
baseline tests whether a GMM is useful when the complete dataset is available.
A gain supports the GMM layer only when class consistency is high and
out-of-bounds generation is acceptably low.

## Preliminary interpretation

On this configuration, the GMM changes size-matched neighborhood coverage by -3.6%. The paired 95% bootstrap interval is below zero for every seed.
Generated samples retain their intended predicted class in 93.3% of cases, while 3.1% of generated rows contain at least one out-of-range feature.
The result does not support a coverage-based necessity claim for the GMM layer on this Rice setup.
Because 100.0% of fitted models select the configured component limit, a larger-component sensitivity run is required before treating this as a final conclusion.
This single-dataset experiment is diagnostic evidence, not a general claim.

## Per-seed results

| Seed | Class consistency | OOB rows | Gain vs all | Gain vs matched | Profile RMSE | Closest agreement | Prediction recovery |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.9345 | 0.0325 | -0.1660 | -0.0298 | 0.0291 | 0.9800 | 0.9500 |
| 43 | 0.9425 | 0.0255 | -0.1749 | -0.0311 | 0.0293 | 0.9900 | 0.9600 |
| 44 | 0.9230 | 0.0345 | -0.1769 | -0.0483 | 0.0282 | 0.9900 | 0.9600 |
