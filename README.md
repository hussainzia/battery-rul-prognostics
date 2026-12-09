# Battery Health & Remaining-Useful-Life Prognostics

*A reproducible machine-learning study on the NASA Ames Li-ion battery aging dataset.*

**Abstract.** We study two problems for lithium-ion cells: **estimating state of health (SOH)** and **predicting remaining useful life (RUL)**. Every result is measured on a battery the model has **never seen** (leave-one-cell-out).

For SOH, we compare five model families on four groups of health indicators taken from the charge curve, the first minutes of discharge, and impedance. Expressing the indicators *relative to each cell's first cycles* lets plain **ridge regression reach 35 mAh RMSE (about 2% error)**. This beats gradient boosting, random forests, a Gaussian process and a neural network. The tree models fail for a clear reason: they cannot extrapolate below the range of capacities seen in training. **Split-conformal prediction** gives 90% intervals with **89% empirical coverage**, whereas the Gaussian process's own Bayesian intervals cover only **48%** on new cells.

For RUL, a **Bayesian particle filter whose prior comes from the other cells** ("fleet knowledge"), with its noise settings calibrated on the training cells only, predicts end of life within **14 cycles on average**. That compares with 27 cycles for the same filter with a vague prior, 50 for linear extrapolation and 70 for an LSTM ensemble.

![Capacity fade](assets/capacity_fade.png)

## 1. Research questions

1. **RQ1 - Features:** which measurable signals best indicate battery health, and do they transfer to a new cell?
2. **RQ2 - Models:** how do linear, tree-based, kernel and neural models compare under cell-to-cell distribution shift?
3. **RQ3 - Uncertainty:** are the prediction intervals honest on a new battery?
4. **RQ4 - Prognostics:** how early and how accurately can end of life be predicted, and how much does prior knowledge from other cells help?

## 2. Data

[NASA Ames Prognostics Center of Excellence battery data](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (Saha & Goebel, 2007). It covers four 18650 cells rated at 2 Ah and cycled at 24 °C:
- **Charge:** constant current at 1.5 A up to 4.2 V, then constant voltage until the current falls to 20 mA.
- **Discharge:** 2 A until the cutoff voltage.
- **Impedance:** EIS measurements taken periodically.

End of life (EOL) is **1.4 Ah**, which is 70% of rated capacity.

| Cell | Discharge cycles | Initial capacity | EOL cycle |
|---|---:|---:|---:|
| B0005 | 168 | 1.86 Ah | 125 |
| B0006 | 168 | 2.04 Ah | 109 |
| B0007 | 168 | 1.89 Ah | never reached (censored) |
| B0018 | 132 | 1.86 Ah | 97 |

B0007 never reaches 1.4 Ah during the test. For RUL it is **censored**: it is used for training and for priors, but it cannot be scored. The capacity curves show **regeneration spikes** after rest periods, which every prognostic method must cope with.

The processed per-cycle table is included as `data/nasa_cycles.csv`. `python -m batteryrul.build_data` rebuilds it from the raw `.mat` files, which download automatically (about 56 MB).

## 3. Method

### 3.1 Health indicators

| Group | Features | Why |
|---|---|---|
| **Charge curve** | constant-current phase time, constant-voltage phase time, start voltage, temperature rise, charge put in during the constant-current phase | Aged cells reach 4.2 V sooner and spend longer in the constant-voltage phase. Fleets charge predictably, so this is easy to observe in practice |
| **Early discharge** | voltage drop in the first 60 s, voltage at 300 s, time from 3.9 to 3.7 V, temperature rise in the first 300 s | Only the first minutes are used, so no full discharge is needed |
| **Impedance** | Re (electrolyte resistance), Rct (charge-transfer resistance) | Physical aging markers, but measured only occasionally |

**Leakage check.** The time to peak temperature correlates **0.997** with capacity. That is not a discovery: the cell is hottest when the discharge ends, so this feature *is* the full discharge time, which at 2 A *is* the capacity. It is extracted but excluded. Total discharge time is excluded for the same reason.

**Feature reference.** In *absolute* mode the raw feature values are used. In *relative* mode, each feature and the target are taken **relative to the mean of the cell's first 5 cycles**, which in the field is one reference measurement when a battery is commissioned. This removes offsets between cells, such as B0006 starting 9% higher than the others.

### 3.2 Models and protocol

The SOH models are ridge regression, random forest, histogram gradient boosting, a Gaussian process (ARD RBF kernel plus white noise) and an MLP. **Leave-one-cell-out cross-validation** is used throughout, so no cycle of the test cell is ever seen in training.

**Uncertainty.** We use split-conformal prediction with a **cell-grouped calibration**. For each test cell, residuals come from an inner leave-one-cell-out loop over the training cells, so the calibration includes cell-to-cell variation. This is compared with the Gaussian process's native Bayesian intervals.

### 3.3 Prognostics

From cycle *k* (40, 60, 80) onward, the models see only the test cell's capacity history up to *k*:

- **Linear extrapolation:** a least-squares line.
- **Particle filter:** a state-space model of relative capacity *s* and fade rate *r*. The level and the rate each follow a random walk, and observations have a Student-t likelihood so that regeneration spikes don't dominate. It runs 4,000 particles with systematic resampling and is propagated forward until each particle crosses the EOL threshold, which gives a full EOL distribution.
  - *Fleet prior:* the initial fade rate is ~ N(mean, sd) of the other cells' fade rates.
  - *Vague prior:* N(0, 0.01²) (ablation).
  - **Nested calibration:** the two process-noise levels are chosen by grid search **using only the training cells**, each predicted from the others.
- **LSTM ensemble:** five LSTMs trained on 20-cycle windows of the *shape* of recent fade (other cells plus the observed prefix), rolled forward recursively.

**Metrics:** absolute RUL error (cycles), relative accuracy, the α-λ criterion (within ±20% of the true RUL; Saxena et al., 2008), and 90% interval coverage.

## 4. Results

### RQ1-RQ2: SOH estimation on unseen cells

![SOH heatmap, relative](assets/soh_heatmap_relative.png)
![SOH heatmap, absolute](assets/soh_heatmap_absolute.png)

| | Ridge | Random forest | Gradient boosting | Gaussian process | MLP |
|---|---:|---:|---:|---:|---:|
| **Relative, all features** | **35.0** | 41.9 | 44.8 | 78.1 | 160.3 |
| Absolute, all features | 83.7 | 66.8 | 63.4 | 55.2 | 252.1 |

RMSE in mAh, averaged over the four held-out cells. The best model is ridge on relative features, with an RMSE of 37 / 49 / 23 / 30 mAh on B0005 / B0006 / B0007 / B0018, which is 1.2-3.0% mean absolute percentage error.

**Findings**
- **A per-cell reference matters more than model choice.** Moving from absolute to relative features cut ridge regression's error by 58%.
- **Tree ensembles cannot extrapolate.** B0006 fades deeper than any training cell, and gradient boosting simply flatlines at the lowest capacity it has seen (orange curve below). The linear model extrapolates correctly.
- **Charge and early-discharge signals carry nearly all of the information.** Impedance alone is weak (over 150 mAh), because it is sampled rarely and is noisy. Adding it to the other two groups changes little.
- **With only 4 cells, the neural network is the worst model in every setting.** This is a data-size limit, not an architecture problem.

![SOH predictions](assets/soh_predictions.png)

### RQ3: Are the intervals honest?

| 90% interval method | Coverage (all cells) | Mean width |
|---|---:|---:|
| **Split-conformal, ridge (relative)** | **88.8%** | 141 mAh |
| Split-conformal, Gaussian process (absolute) | 95.0% | 247 mAh |
| Gaussian process Bayesian interval | **48.1%** | 102 mAh |

The Gaussian process's posterior assumes the test cell looks like the training cells. **Under cell-to-cell shift its intervals are far too narrow.** Conformal intervals calibrated *across cells* reach nominal coverage without distributional assumptions. The remaining miss is B0006 (63% coverage), the one cell that degrades outside the training range.

![Conformal](assets/soh_conformal.png)

### RQ4: Remaining-useful-life prognostics

| Method | Mean abs. RUL error (cycles) | Relative accuracy | α-λ hit rate | 90% interval coverage |
|---|---:|---:|---:|---:|
| **Particle filter (fleet prior)** | **14.0** | **0.73** | **0.44** | 100% (mean width 101) |
| Particle filter (vague prior) | 27.2 | 0.54 | 0.33 | 100% (mean width 121) |
| Linear extrapolation | 50.1 | 0.28 | 0.33 | - |
| LSTM ensemble | 69.8 | -0.22 | 0.11 | 22% |

![RUL errors](assets/rul_errors.png)

**Findings**
- **Fleet knowledge halves the error** (27 to 14 cycles). The gain is largest early in life, at cycle 40: 47 to 20 cycles. This is exactly when a single cell's own data says little.
- **Noise calibration matters as much as the model.** Nested calibration consistently chose a *higher* level noise, so the filter treats regeneration spikes as noise instead of as changes in fade rate.
- **Linear extrapolation is badly biased early on.** Fade accelerates over life, so at cycle 40 linear extrapolation predicts EOL at cycle 414 for B0005, whose true EOL is 125.
- **The data-driven LSTM is the least reliable method here.** With three training trajectories its ensemble members disagree strongly. It improves late in life but never beats the filter.
- **The particle-filter intervals always contain the truth but are wide** (about 100 cycles), so they are conservative rather than sharp.

![RUL example](assets/rul_example.png)

## 5. Limitations

- **Four cells** is a small sample, so effect sizes are indicative and not statistically tested. The code takes any per-cycle table, so the natural next step is the 124-cell Severson et al. (2019) dataset.
- All cells were tested at one temperature and one discharge current. Transfer across operating conditions is not tested.
- RUL is evaluated at three prediction points on three uncensored cells, which is 9 forecasts per method.
- The 1.4 Ah EOL threshold is a convention. Results depend on it.

## 6. Reproduce

```bash
git clone https://github.com/hussainzia/battery-rul-prognostics.git
cd battery-rul-prognostics
pip install -r requirements.txt

python run_experiments.py           # all experiments, ~10 min on a laptop CPU (the LSTM is the slow part)
python run_experiments.py --fast    # 3 SOH models, no LSTM, ~3 min
pytest                              # 12 tests
```

Outputs go to `results/`: the CSV tables, every figure, and `RESULTS.md`. A copy of the full results from the run shown here is in [`assets/RESULTS.md`](assets/RESULTS.md).

```
battery-rul-prognostics/
├── run_experiments.py          # runs everything, writes results/RESULTS.md
├── batteryrul/
│   ├── data.py                 # download, parse .mat, feature extraction, EOL
│   ├── build_data.py           # rebuild data/nasa_cycles.csv from raw files
│   ├── soh.py                  # SOH benchmark, relative features, conformal intervals
│   ├── prognostics.py          # linear, particle filter, LSTM, nested calibration, metrics
│   └── plots.py
├── data/nasa_cycles.csv        # processed per-cycle features (636 cycles)
└── tests/                      # feature extraction, filter, conformal coverage, metrics
```

## References

- B. Saha and K. Goebel, "Battery Data Set," NASA Ames Prognostics Data Repository, 2007.
- B. Saha, K. Goebel, S. Poll, J. Christophersen, "Prognostics methods for battery health monitoring using a Bayesian framework," *IEEE Trans. Instrumentation and Measurement*, 2009.
- A. Saxena et al., "Metrics for evaluating performance of prognostic techniques," *IEEE PHM*, 2008.
- V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World* (conformal prediction), 2005.
- K. Severson et al., "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy*, 2019.

## License

Code: MIT. Data: NASA Ames PCoE (U.S. Government work, public domain).

---
Made by [Hussain Zia](https://github.com/hussainzia)
