# closed-form parameter extraction and bandgap metrology in non-ideal semiconductor junctions

semiconductors have a bandgap. electrons sit in the valence band, locked in covalent bonds. to conduct current they must jump to the conduction band. that jump costs energy: 1.12 ev for silicon, 0.66 ev for germanium, 1.42 ev for gaas.

this project measures that gap from experimental data, and extracts the four parameters that govern a non-ideal diode.

**full source, data, and compiled paper:** [su6u/uni/physics/mini/01](https://github.com/su6u/uni/tree/main/physics/mini/01)

## team

| name | roll number |
|------|-------------|
| Anshu Kumar | 26WU0101012 |
| Basavaraj K | 26WU0101021 |
| Anushka Chanda | 26WU0101013 |
| Amritpal Singh Sekhon | 26WU0101011 |

## what this does

- measure bandgap from four independent routes: optical absorption (tauc), four-probe resistivity, arrhenius from i-v, and led turn-on voltage
- extract diode parameters (η, i_s, r_s, r_sh) using the exact lambert w solution without approximations
- stress-test extraction methods by regenerating data with noise 200 times and measuring parameter scatter
- validate against theory: 1-d drift-diffusion + poisson solver for built-in voltage and depletion width

## figures

<p align="center">
  <img src="paper/figures/fig_monte_carlo_estimator_comparison.gif" width="48%" />
  <img src="paper/figures/fig_pn_junction_bias_sweep.gif" width="48%" />
</p>
<p align="center">
  <img src="paper/figures/fig_temperature_dependent_physics.gif" width="70%" />
</p>

## objectives

| # | what | how |
|---|------|-----|
| 1 | determine the energy bandgap | tauc optical, four-probe resistivity, arrhenius, led turn-on |
| 2 | study temperature dependence | varshni model, 25 to 95°c diode series, 30 to 800 k carriers |
| 3 | understand intrinsic vs extrinsic | three-regime carrier statistics with dopant freeze-out |
| 4 | obtain v-i characteristics | exact lambert w model, three commercial diodes |
| 5 | extract diode parameters | η, i_s, r_s, r_sh via three methods, barrier height |
| 6 | compare with theory | 1-d drift-diffusion poisson, varshni curves, ground truth |

## run it

```bash
pip install -e ".[dev]"
python -m semiphys.extraction.monte_carlo
pytest -q
```

requires python 3.10+, numpy, scipy, pandas, matplotlib, torch. the compiled report is at [paper/main.pdf](paper/main.pdf).
