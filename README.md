# Monte Carlo Simulation of Correlated Credit Defaults

Independent application of undergraduate Probability coursework to financial risk management. This is a hypothetical one-year portfolio study, not an assigned course project or an empirical estimate of a bank's risk.

**Research question:** How does dependence between borrowers change the distribution of portfolio credit losses, particularly extreme losses, when each borrower's marginal default probability remains fixed?

## Main findings

For 1,000 borrowers with 2% default probability, $100,000 exposure and 60% loss given default, expected loss is always $1.2 million. In the one-factor Gaussian model, increasing latent asset correlation from 0% to 50% increases theoretical 99% VaR from $1.86 million to $16.92 million and 99% Expected Shortfall from $1.962 million to $24.467 million. The variance of total defaults increases from 19.6 to 3,003.9. A moderate exceedance probability, P(D ≥ 50), peaks at 30% among the six tested correlations rather than increasing throughout.

## Run on macOS

Use Python 3.10 or newer (3.12 recommended). Open Terminal, unzip the downloaded repository, and change into its folder (adjust the path if you saved it elsewhere):

```bash
cd ~/Downloads/correlated_credit_defaults
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest -v
python credit_defaults.py
```

The script writes tables and PNG plots into `results/` and `figures/`. It does not require any API keys, network access, or external data. Default seed is 2027 and default simulation count is 1,000,000 per correlation; six primary runs plus 15 additional convergence runs (five seeds at each of three correlations) draw 21 million portfolio outcomes in total. The convergence runs reuse prefixes within a seed; the prefixes are not independent experiments. To run a smaller study or preserve the provided results:

```bash
python credit_defaults.py --simulations 100000 --seed 42 --output alternative_run
```

The full CLI requires at least 100,000 draws per primary setting. Exact numerical results may differ slightly with different library versions. `results/run_info.txt` records the versions used. `requirements.txt` gives compatible version ranges; `requirements-verified.txt` records the four direct package versions from the verified run (use Python 3.13 for that environment).

## Repository contents

- `credit_defaults.py`: simulation, theoretical benchmarks, approximation comparisons, uncertainty calculations, validation and plotting.
- `test_credit_defaults.py`: 10 unit tests (standard library unittest).
- `DERIVATIONS.md`: detailed mathematics and implementation walkthrough.
- `REPORT.md`: concise study, findings, limitations and references.
- `results/default_summary.csv`: means, variances, SDs, quantiles, tail probabilities, MC standard errors and pointwise confidence intervals.
- `results/financial_risk.csv`: expected loss, unexpected loss (defined as loss SD), VaR/ES at 95%, 99%, 99.9%, and strict loss exceedance probabilities at $3M, $6M and $10M. Includes simulation estimates, VaR intervals, approximate ES standard errors, and loss exceedance intervals.
- `results/independent_pmf.csv`, `approximation_errors.csv`, `approximation_tails.csv`: exact, Poisson, normal (continuity-corrected) and empirical comparisons.
- `results/all_distributions.csv`: full theoretical and empirical PMFs (0–1,000 defaults).
- `results/validation.csv`: quadrature refinement, adaptive tail checks, moment agreement and standardized simulation errors.
- `results/convergence.csv`: sample size and seed sensitivity. `tests.txt`, `run_log.txt`, `run_info.txt`: verification records.
- `figures/`: six generated charts. Loss distribution is shown as an exceedance curve; full probability masses are in the CSV files.

## Model choices and caveats

The model is homogeneous, with fixed PD, EAD and LGD, a single standard-normal macro factor, and constant nonnegative latent correlation. It uses a conditional binomial draw instead of materializing a million-by-thousand borrower array. Confidence intervals measure simulation error conditional on the assumed model, not real-world parameter uncertainty. Extreme independent tails are too rare for ordinary Monte Carlo, so exact binomial probabilities are the benchmark. No claim of regulatory compliance, predictive performance or empirical calibration is made. See the report for limitations.

## Development note
This educational implementation was developed with AI assistance. Review and reproduce the calculations independently before relying on the results.
