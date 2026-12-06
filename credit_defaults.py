import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import beta, binom, norm, poisson

N = 1000
PD = 0.02
EAD = 100_000
LGD = 0.60
LOSS = EAD * LGD
CORRELATIONS = (0, .05, .10, .20, .30, .50)
SEED = 2027


def default_probability(m, rho, p=PD):
    if not 0 <= rho < 1 or not 0 < p < 1:
        raise ValueError('Use 0 <= rho < 1 and 0 < p < 1.')
    return norm.cdf((norm.ppf(p) - np.sqrt(rho) * m) / np.sqrt(1 - rho))


def simulate_defaults(n_sims, rho, rng, n=N, p=PD):
    if rho == 0:
        return rng.binomial(n, p, n_sims)
    # Given the common factor, borrowers default independently.
    m = rng.standard_normal(n_sims)
    return rng.binomial(n, default_probability(m, rho, p))


def total_defaults(draws, n=N):
    return np.bincount(draws, minlength=n + 1) / len(draws)


def joint_default_probability(rho, p=PD):
    if rho == 0:
        return p ** 2
    value, _ = quad(lambda m: default_probability(m, rho, p) ** 2 * norm.pdf(m),
                    -12, 12, epsabs=1e-13, epsrel=1e-11)
    return value


def theoretical_variance(rho, n=N, p=PD):
    covariance = joint_default_probability(rho, p) - p ** 2
    return n * p * (1 - p) + n * (n - 1) * covariance


def theoretical_pmf(rho, n=N, p=PD, nodes=1024):
    k = np.arange(n + 1)
    if rho == 0:
        return binom.pmf(k, n, p)
    # Integrate the conditional binomial PMF against the normal density.
    x, w = roots_legendre(nodes)
    m = 12 * x
    weights = 12 * w * norm.pdf(m)
    q = default_probability(m, rho, p)
    return np.sum(weights[:, None] * binom.pmf(k[None, :], n, q[:, None]), axis=0)


def theoretical_tail(k, rho, n=N, p=PD):
    if rho == 0:
        return binom.sf(k - 1, n, p)
    value, _ = quad(lambda m: binom.sf(k - 1, n, default_probability(m, rho, p)) * norm.pdf(m),
                    -12, 12, epsabs=1e-14, epsrel=1e-10)
    return value


def expected_loss(n=N, p=PD, ead=EAD, lgd=LGD):
    return n * p * ead * lgd


def get_var(pmf, alpha):
    return int(np.searchsorted(np.cumsum(pmf), alpha, side='left'))


def expected_shortfall(pmf, alpha):
    # The positive-part formula includes just enough mass at VaR.
    q = get_var(pmf, alpha)
    return q + np.dot(np.maximum(np.arange(len(pmf)) - q, 0), pmf) / (1 - alpha)


def probability_interval(hits, n, confidence=.95):
    # Exact Clopper-Pearson interval, including zero observed events.
    a = (1 - confidence) / 2
    low = beta.ppf(a, hits, n - hits + 1) if hits else 0.0
    high = beta.ppf(1 - a, hits + 1, n - hits) if hits < n else 1.0
    return low, high


def quantile_interval(pmf, alpha, size):
    # Distribution-free order statistic interval; conservative for atoms.
    lo = int(binom.ppf(.025, size, alpha))
    hi = int(binom.ppf(.975, size, alpha)) + 1
    lower = 0 if lo < 1 else get_var(pmf, lo / size)
    upper = len(pmf) - 1 if hi > size else get_var(pmf, hi / size)
    return lower, upper


def distribution_stats(pmf):
    k = np.arange(len(pmf))
    mean = np.dot(k, pmf)
    variance = np.dot((k - mean) ** 2, pmf)
    return {'mean': mean, 'variance': variance, 'sd': np.sqrt(variance),
            'median': get_var(pmf, .5), 'q95': get_var(pmf, .95),
            'q99': get_var(pmf, .99), 'q999': get_var(pmf, .999),
            'p50': pmf[50:].sum(), 'p100': pmf[100:].sum()}


def compare_models(empirical, out):
    k = np.arange(N + 1)
    exact = binom.pmf(k, N, PD)
    mu, sd = N * PD, np.sqrt(N * PD * (1 - PD))
    lower, upper = (k - .5 - mu) / sd, (k + .5 - mu) / sd
    normal = np.where(k < mu, norm.cdf(upper) - norm.cdf(lower),
                      norm.sf(lower) - norm.sf(upper))
    distributions = {'binomial': exact, 'poisson': poisson.pmf(k, mu),
                     'normal_cc': normal, 'monte_carlo': empirical}
    pd.DataFrame({'defaults': k, **distributions}).to_csv(out / 'independent_pmf.csv', index=False)
    errors = []
    for name, pmf in distributions.items():
        errors.append({'model': name, 'total_variation': .5 * (np.abs(pmf - exact).sum() + max(0, 1-pmf.sum())),
                       'max_cdf_error_on_support': np.max(np.abs(np.cumsum(pmf) - np.cumsum(exact))),
                       'max_pmf_error': np.max(np.abs(pmf - exact)), 'mass_on_0_to_n': pmf.sum()})
    pd.DataFrame(errors).to_csv(out / 'approximation_errors.csv', index=False)
    rows = []
    for threshold in (10, 20, 30, 40, 50, 100):
        truth = binom.sf(threshold - 1, N, PD)
        for name, estimate in [('binomial', truth), ('poisson', poisson.sf(threshold - 1, mu)),
                               ('normal_cc', norm.sf((threshold - .5 - mu) / sd)),
                               ('monte_carlo', empirical[threshold:].sum())]:
            rows.append({'threshold': threshold, 'model': name, 'probability_ge': estimate,
                         'absolute_error': abs(estimate - truth), 'relative_error': (estimate - truth) / truth})
    pd.DataFrame(rows).to_csv(out / 'approximation_tails.csv', index=False)
    return distributions


def convergence_check(size, seed, out):
    sizes = sorted({s for s in (100, 1000, 10000, 100000, 500000, size) if s <= size})
    rows = []
    for rho in (0, .2, .5):
        truth = theoretical_tail(50, rho)
        for offset in range(5):
            trial_seed = seed + 100 + offset
            draws = simulate_defaults(size, rho, np.random.default_rng(trial_seed))
            for s in sizes:
                sample = draws[:s]
                hits = np.count_nonzero(sample >= 50)
                low, high = probability_interval(hits, s)
                rows.append({'rho': rho, 'seed': trial_seed, 'simulations': s,
                             'mean': sample.mean(), 'mean_error': sample.mean() - N * PD,
                             'p50': hits / s, 'p50_error': hits / s - truth,
                             'p50_ci_low': low, 'p50_ci_high': high,
                             'p50_theory': truth})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'convergence.csv', index=False)
    return frame


def plot_results(pmf_frame, distributions, summary, financial, convergence, folder):
    plt.rcParams.update({'figure.dpi': 130, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2})
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / (name + '.png'), dpi=180, bbox_inches='tight')
        plt.close(fig)

    k = np.arange(N + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, pmf in distributions.items():
        ax.plot(k[:65], pmf[:65], label=name.replace('_', ' '), linestyle='--' if name == 'monte_carlo' else '-')
    ax.set(xlabel='Number of defaults', ylabel='Probability mass', title='Independent defaults: exact, approximate and simulated')
    ax.legend()
    save(fig, '01_independent_comparison')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for rho in CORRELATIONS:
        part = pmf_frame[pmf_frame.rho == rho]
        ax.plot(k[:251], part.theory_pmf.iloc[:251], label=f'{rho:.0%}')
    ax.set(xlabel='Number of defaults (first 250 shown)', ylabel='Probability mass', title='Dependence changes the shape of the default distribution')
    ax.legend(title='Asset correlation')
    save(fig, '02_default_distributions')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for rho in CORRELATIONS:
        part = pmf_frame[pmf_frame.rho == rho]
        survival = np.cumsum(part.theory_pmf.to_numpy()[::-1])[::-1]
        ax.plot(k * LOSS / 1e6, np.maximum(survival, 1e-45), label=f'{rho:.0%}')
    ax.set(xlim=(0, 30), ylim=(1e-12, 1), yscale='log', xlabel='Loss threshold ($ millions)',
           ylabel='P(loss ≥ threshold)', title='Portfolio loss exceedance curves')
    ax.legend(title='Asset correlation')
    save(fig, '03_loss_distributions')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for threshold, marker in [(50, 'o'), (100, 's')]:
        x = summary.rho * 100
        ax.plot(x, summary[f'p{threshold}_theory'], marker=marker, label=f'P(D ≥ {threshold}), theory')
        estimates = summary[f'p{threshold}_mc'].to_numpy()
        low = summary[f'p{threshold}_ci_low'].to_numpy()
        high = summary[f'p{threshold}_ci_high'].to_numpy()
        positive = estimates > 0
        ax.errorbar(x[positive], estimates[positive], yerr=[estimates[positive]-low[positive], high[positive]-estimates[positive]],
                    fmt=marker, capsize=3, color='black', markersize=4)
        ax.scatter(x[~positive], high[~positive], marker='v', color='black', s=40)
    ax.set(yscale='log', xlabel='Asset correlation (%)', ylabel='Probability', title='Extreme default probabilities and 95% Monte Carlo intervals')
    ax.text(.02, .03, 'Black downward triangles: upper confidence limit for zero hits', transform=ax.transAxes, fontsize=8)
    ax.legend()
    save(fig, '04_tail_probabilities')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for alpha in (95, 99, 999):
        label = '99.9' if alpha == 999 else str(alpha)
        for metric, style in [('var', '-'), ('es', '--')]:
            ax.plot(financial.rho * 100, financial[f'{metric}{alpha}_theory'] / 1e6, style, marker='o', label=f'{label}% {metric.upper()}')
    ax.axhline(expected_loss() / 1e6, color='gray', linestyle=':', label='Expected loss')
    ax.set(xlabel='Asset correlation (%)', ylabel='Risk measure ($ millions)', title='Tail loss risk rises despite constant expected loss')
    ax.legend(ncol=2)
    save(fig, '05_var_es')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    part = convergence[convergence.rho == .2]
    for _, run in part.groupby('seed'):
        axes[0].plot(run.simulations, run['mean'], marker='o', alpha=.65)
        axes[1].plot(run.simulations, run.p50, marker='o', alpha=.65)
    axes[0].axhline(N * PD, color='black', linestyle='--', label='Theory')
    axes[1].axhline(theoretical_tail(50, .2), color='black', linestyle='--', label='Theory')
    for ax, ylabel in zip(axes, ['Estimated mean defaults', 'Estimated P(D ≥ 50)']):
        ax.set(xscale='log', xlabel='Simulations (nested within seed)', ylabel=ylabel)
        ax.legend()
    fig.suptitle('Monte Carlo convergence at 20% asset correlation (five seeds)')
    save(fig, '06_convergence')


def main(size=1_000_000, seed=SEED, output=None):
    root = Path(output) if output else Path(__file__).resolve().parent
    out, figures = root / 'results', root / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rows, financial, checks, pmfs = [], [], [], []
    seeds = np.random.SeedSequence(seed).spawn(len(CORRELATIONS))
    for rho, child in zip(CORRELATIONS, seeds):
        draws = simulate_defaults(size, rho, np.random.default_rng(child))
        empirical = total_defaults(draws)
        theory = theoretical_pmf(rho)
        coarse = theoretical_pmf(rho, nodes=512)
        fine = theoretical_pmf(rho, nodes=2048)
        a, b = distribution_stats(theory), distribution_stats(empirical)
        var = theoretical_variance(rho)
        indicator_corr = (joint_default_probability(rho) - PD ** 2) / (PD * (1-PD))
        row = {'rho': rho, 'indicator_corr': indicator_corr, 'simulations': size}
        for metric in a:
            row[f'{metric}_theory'] = a[metric]
            row[f'{metric}_mc'] = b[metric]
        # Mean CLT and asymptotic variance/SD standard errors.
        sample_var = draws.var(ddof=1)
        fourth = np.mean((draws - draws.mean()) ** 4)
        var_se = np.sqrt(max(0, (fourth - sample_var ** 2) / size))
        row.update(mean_se=np.sqrt(sample_var / size), variance_se=var_se,
                   sd_se=var_se / (2 * np.sqrt(sample_var)))
        for metric in ('mean', 'variance', 'sd'):
            row[f'{metric}_ci_low'] = b[metric] - 1.96 * row[f'{metric}_se']
            row[f'{metric}_ci_high'] = b[metric] + 1.96 * row[f'{metric}_se']
        for name, alpha in [('median', .5), ('q95', .95), ('q99', .99), ('q999', .999)]:
            row[f'{name}_ci_low'], row[f'{name}_ci_high'] = quantile_interval(empirical, alpha, size)
        for threshold in (50, 100):
            hits = np.count_nonzero(draws >= threshold)
            row[f'p{threshold}_hits'] = hits
            row[f'p{threshold}_se'] = np.sqrt((hits/size) * (1-hits/size) / size)
            row[f'p{threshold}_ci_low'], row[f'p{threshold}_ci_high'] = probability_interval(hits, size)
        rows.append(row)
        f = {'rho': rho, 'expected_loss_theory': expected_loss(), 'expected_loss_mc': b['mean'] * LOSS,
             'unexpected_loss_sd_theory': np.sqrt(var) * LOSS, 'unexpected_loss_sd_mc': b['sd'] * LOSS}
        for name, alpha in [(95, .95), (99, .99), (999, .999)]:
            for label, pmf in [('theory', theory), ('mc', empirical)]:
                f[f'var{name}_{label}'] = get_var(pmf, alpha) * LOSS
                f[f'es{name}_{label}'] = expected_shortfall(pmf, alpha) * LOSS
            lo, hi = quantile_interval(empirical, alpha, size)
            f[f'var{name}_ci_low'], f[f'var{name}_ci_high'] = lo * LOSS, hi * LOSS
            excess = np.maximum(draws - get_var(empirical, alpha), 0) * LOSS
            f[f'es{name}_se_approx'] = excess.std(ddof=1) / ((1-alpha) * np.sqrt(size))
        for dollars in (3_000_000, 6_000_000, 10_000_000):
            cutoff = int(dollars // LOSS) + 1
            hits = np.count_nonzero(draws >= cutoff)
            label = f'p_loss_gt_{dollars}'
            f[label + '_theory'] = theory[cutoff:].sum()
            f[label + '_mc'] = hits / size
            f[label + '_ci_low'], f[label + '_ci_high'] = probability_interval(hits, size)
        financial.append(f)
        checks.append({'rho': rho, 'pmf_mass': theory.sum(), 'mean_error_from_20': a['mean'] - N * PD,
                       'variance_formula': var, 'variance_pmf': a['variance'], 'variance_error': a['variance'] - var,
                       'max_pmf_delta_512_1024': np.max(np.abs(coarse - theory)),
                       'max_pmf_delta_1024_2048': np.max(np.abs(theory - fine)),
                       'p50_quad': theoretical_tail(50, rho), 'p50_pmf_error': a['p50'] - theoretical_tail(50, rho),
                       'p100_quad': theoretical_tail(100, rho), 'p100_pmf_error': a['p100'] - theoretical_tail(100, rho),
                       'mean_mc_z': (b['mean'] - a['mean']) / row['mean_se'],
                       'variance_mc_z': (b['variance'] - var) / var_se})
        pmfs.append(pd.DataFrame({'rho': rho, 'defaults': np.arange(N + 1), 'theory_pmf': theory, 'mc_pmf': empirical}))
        if rho == 0:
            independent = compare_models(empirical, out)
        print(f'rho={rho:.0%}: mean={b["mean"]:.4f}, SD={b["sd"]:.4f}, P(D>=50)={b["p50"]:.6g}')
    summary, financial, checks, pmf_frame = map(pd.DataFrame, (rows, financial, checks, pd.concat(pmfs, ignore_index=True)))
    summary.to_csv(out / 'default_summary.csv', index=False)
    financial.to_csv(out / 'financial_risk.csv', index=False)
    checks.to_csv(out / 'validation.csv', index=False)
    pmf_frame.to_csv(out / 'all_distributions.csv', index=False)
    convergence = convergence_check(size, seed, out)
    plot_results(pmf_frame, independent, summary, financial, convergence, figures)
    (out / 'run_info.txt').write_text(f'Seed: {seed}\nPrimary simulations per rho: {size}\nPrimary total: {size*len(CORRELATIONS)}\nPython package versions: numpy {np.__version__}, pandas {pd.__version__}, matplotlib {matplotlib.__version__}, scipy {scipy.__version__}\n')
    print(f'Results written to {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simulate correlated credit defaults.')
    parser.add_argument('--simulations', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.simulations < 100_000:
        parser.error('Use at least 100,000 simulations for the full analysis.')
    main(args.simulations, args.seed, args.output)
