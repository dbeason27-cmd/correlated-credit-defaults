# Monte Carlo Simulation of Correlated Credit Defaults

**Independent application of undergraduate Probability coursework**  
One-year hypothetical portfolio | Computational study | Reproducible seed: 2027

## Abstract

This study isolates the effect of borrower dependence on portfolio credit losses while holding individual default probabilities fixed. A binomial model provides the independent benchmark; a one-factor Gaussian model generates dependent defaults. Six million primary portfolio simulations, numerical integration and additional convergence experiments show that the expected loss remains $1.2 million, but theoretical 99% Expected Shortfall increases from $1.962 million to $24.467 million as latent asset correlation rises from 0% to 50%. Moderate exceedance probabilities need not increase monotonically. The analysis illustrates why expected loss is not a sufficient measure of credit risk.

## Design

Each of 1,000 borrowers has one-year PD 2%, EAD $100,000 and LGD 60%. The model assumes fixed homogeneous exposures and recoveries. Conditional on a standard-normal common factor M, the count D is binomial with probability q(M)=Φ((Φ⁻¹(.02)−√ρ M)/√(1−ρ)). At each of six correlation levels, one million independent portfolio scenarios were generated using conditional binomial draws. Deterministic benchmarks use exact binomial probabilities or 1,024-node Gauss-Legendre quadrature. Tail checks use adaptive integration; uncertainty uses exact binomial confidence intervals for event probabilities. The detailed derivation is in DERIVATIONS.md.

## Results

| Asset ρ | Binary default corr. | MC mean | Theory variance | MC variance | Theory median | Theory 95th | Theory 99th |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0% | 19.9965 | 19.60 | 19.56 | 20 | 28 | 31 |
| 5% | 0.664% | 19.9951 | 149.56 | 149.64 | 17 | 43 | 60 |
| 10% | 1.469% | 19.9907 | 307.30 | 306.23 | 15 | 54 | 84 |
| 20% | 3.572% | 20.0374 | 719.08 | 721.02 | 11 | 71 | 130 |
| 30% | 6.451% | 20.0019 | 1,282.70 | 1,284.26 | 7 | 85 | 177 |
| 50% | 15.241% | 20.0331 | 3,003.90 | 3,023.26 | 2 | 104 | 282 |

![Default distributions](figures/02_default_distributions.png)

| Asset ρ | P(D≥50), theory | MC | P(D≥100), theory | MC |
|---:|---:|---:|---:|---:|
| 0% | 7.885e-9 | 0 | 1.255e-38 | 0 |
| 5% | 0.027680 | 0.027630 | 0.00024049 | 0.000258 |
| 10% | 0.064630 | 0.064524 | 0.004550 | 0.004502 |
| 20% | 0.099780 | 0.100242 | 0.022081 | 0.022278 |
| 30% | 0.110420 | 0.110113 | 0.037359 | 0.037392 |
| 50% | 0.105173 | 0.105140 | 0.052823 | 0.052778 |

Zero hits at independence yield a two-sided exact 95% interval [0, 3.689e-6] for each of the two probabilities, not proof of zero risk. At 30% correlation P(D≥50) exceeds its value at 50%, even while the chance of 100 or more defaults increases. Higher dependence shifts mass toward both near-zero and very severe outcomes. The median falls from 20 to 2.

![Tail probabilities](figures/04_tail_probabilities.png)

| Asset ρ | EL ($M) | UL: loss SD ($M) | VaR 99% ($M) | ES 99% ($M) | VaR 99.9% ($M) | ES 99.9% ($M) |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 1.20 | 0.266 | 1.86 | 1.962 | 2.10 | 2.185 |
| 5% | 1.20 | 0.734 | 3.60 | 4.234 | 5.04 | 5.699 |
| 10% | 1.20 | 1.052 | 5.04 | 6.246 | 7.86 | 9.131 |
| 20% | 1.20 | 1.609 | 7.80 | 10.313 | 13.68 | 16.414 |
| 30% | 1.20 | 2.149 | 10.62 | 14.641 | 20.04 | 24.214 |
| 50% | 1.20 | 3.288 | 16.92 | 24.467 | 34.50 | 40.373 |

These are theoretical values; the CSV includes empirical VaR/ES, standard errors, and strict loss exceedances. Unexpected loss is defined as SD(L). Expected Shortfall averages the worst probability mass, including only the required portion of the atom at VaR. It is not simply the conditional expectation above or at VaR.

![Value at Risk and Expected Shortfall](figures/05_var_es.png)

## Validation and approximation error

| Independence method | Total variation vs exact | Maximum CDF error |
|---|---:|---:|
| Poisson | 0.004866 | 0.002609 |
| Normal, continuity corrected | 0.027409 | 0.014321 |
| Monte Carlo (1M) | 0.001951 | 0.000514 |

At 30 defaults or more, the Poisson approximation overestimates the exact probability by 5.42% and the normal approximation underestimates it by 22.97%. At 50 or more, the Poisson relative error is +58.0% and the normal relative error is −99.83%. Close central fits do not ensure accurate far tails. Exact binomial probabilities are inexpensive and preferred here.

The maximum absolute PMF change between 1,024 and 2,048 integration nodes was 1.02e-13; maximum absolute difference between PMF-summed and adaptive-integral tail probabilities was 2.17e-15. The separate variance formula agreed with the PMF to within 5.78e-11 defaults squared. An initial 512-node calculation failed a relative tail tolerance at 50% correlation; refinement resolved the discrepancy. All ten final unit tests passed. Across six primary runs, the maximum absolute mean and variance standardized discrepancies were 1.40 and 1.56 estimated standard errors, respectively (rounded upward). These checks do not constitute empirical model validation.

At 20% asset correlation, across five independent seeds the mean estimate RMSE fell from 1.117 defaults at 100 draws to 0.0326 at one million; the 50-default probability RMSE fell from 0.02770 to 0.000319. This is consistent with Monte Carlo convergence, though five replications are too few to precisely estimate a convergence exponent. Prefixes within a seed are nested. The additional seed study ran at 0%, 20%, and 50% correlation.

![Convergence](figures/06_convergence.png)

## Limitations and interpretation

This is a controlled mathematical experiment, not a calibrated credit-risk forecasting model. Real borrowers differ by sector, geography, credit quality, loan size and collateral. A single constant correlation ignores sector clusters, changing macro regimes and contagion; a Gaussian copula with correlation below one has zero asymptotic lower-tail dependence, although it still produces meaningful clustering at finite default thresholds. In crises, PD, EAD and LGD may change together. Fixed annual PD and LGD, no timing of default and no parameter-estimation error simplify the exercise. The 50% correlation is a stress assumption, not an empirical estimate. Future extensions could compare a multifactor or Student-t copula, varying PD and LGD, or importance sampling for rare events. Simulation confidence intervals cannot measure these model risks. Results are not risk capital recommendations or a regulatory model.

## Conclusion

Marginal PD determines expected loss, while the joint distribution determines default clustering and tail exposure. Even small binary default correlations can have a major effect because there are nearly a million ordered borrower pairs. Portfolio managers therefore need distributional risk measures in addition to expected loss. In this experiment, 99% ES grew by about 12.47 times without any change in expected loss.

## References and model context

- Basel Committee on Banking Supervision (2005), *An Explanatory Note on the Basel II IRB Risk Weight Functions*. https://www.bis.org/publications/explanatory-note-basel-ii-irb-risk-weight-functions — background on the economic foundations of IRB risk modeling; this project is not the Basel capital formula.
- Acerbi, C. and Tasche, D. (2002), *On the coherence of expected shortfall*, Journal of Banking & Finance 26(7), 1487–1503. https://doi.org/10.1016/S0378-4266(02)00283-2 — discrete-distribution ES and coherence.

## Suggested résumé bullets (after reproducing and understanding the analysis)

- Applied undergraduate probability theory to simulate 6M portfolio scenarios across six asset-correlation levels, validating default distributions against exact binomial probabilities and numerical integration with 95% Monte Carlo confidence intervals.
- Quantified systemic credit risk in a hypothetical $100M loan portfolio, showing 99% Expected Shortfall increased from $1.96M to $24.47M while theoretical expected loss remained $1.20M.
