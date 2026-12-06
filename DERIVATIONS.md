# Mathematical derivations and implementation guide

## 1. Independent defaults

Let n = 1,000, p = 0.02 and I_i = 1 if borrower i defaults during the year, 0 otherwise. Then I_i ~ Bernoulli(p), E[I_i] = p, and since I_i² = I_i, Var(I_i) = p(1-p). Let D = sum_i I_i. By linearity E[D] = np = 20; under independence covariance terms vanish, so Var(D) = np(1-p) = 19.6 and SD(D) = 4.42719.

Exactly k defaults can occur in C(n,k) distinct subsets. Each subset has probability p^k(1-p)^(n-k), so P(D=k) = C(n,k)p^k(1-p)^(n-k). The tail P(D≥k) = 1-F(k-1) is evaluated using `binom.sf(k-1, n, p)` rather than subtracting a CDF from 1 (which loses precision in rare tails).

Poisson approximation: with n large, p small and np=λ fixed in the limiting argument, D approximately follows Poisson(λ), with mass exp(-λ)λ^k/k!, λ=20. Its variance is 20, close to 19.6. A standard Le Cam bound gives total variation ≤ np² = 0.4 (loose here); observed TV is much smaller. Normal approximation follows the CLT when np and n(1-p) are sufficiently large; here 20 and 980 are adequate for central probabilities but not a guarantee of relative accuracy in far tails. Let μ=np, σ=sqrt(np(1-p)); approximate P(D=k) by Φ((k+0.5-μ)/σ)-Φ((k-0.5-μ)/σ), and P(D≥k) by 1-Φ((k-0.5-μ)/σ). The correction treats integer masses as unit-width bins. The normal approximation allocates a little probability outside the physical support. `compare_models` uses stable survival-function differences on the right and reports total variation (including mass outside 0…n), maximum absolute CDF error, absolute and signed relative tail errors.

## 2. One-factor Gaussian dependence

Take independent standard normals M, E_1,…,E_n and define Z_i = sqrt(ρ) M + sqrt(1-ρ) E_i, 0 ≤ ρ < 1. Then E[Z_i]=0, Var(Z_i)=ρ+(1-ρ)=1, and each Z_i is normal. For distinct i,j, Cov(Z_i,Z_j)=ρ because the only shared term is M; hence Corr(Z_i,Z_j)=ρ. This is latent asset correlation, NOT correlation between binary defaults.

Set c=Φ^{-1}(p) ≈ -2.05375 and I_i=1{Z_i≤c}. Since Z_i is standard normal, P(I_i=1)=Φ(c)=p at every ρ. Conditional on M=m,

P(I_i=1 | M=m) = P(E_i≤(c-sqrt(ρ)m)/sqrt(1-ρ))
                = Φ((c-sqrt(ρ)m)/sqrt(1-ρ)) = q(m).

The E_i remain independent given M, so D | M=m ~ Binomial(n,q(m)). A bad common factor (negative m) increases q. `default_probability` implements q; `simulate_defaults` draws one M and one binomial per portfolio, not n separate borrower shocks. This is distributionally exact for the count given these homogeneous assumptions, not an approximation. Different portfolio scenarios are independent even though borrowers within each scenario are dependent.

The unconditional default count is a binomial mixture:

P(D=k) = ∫ C(n,k) q(m)^k [1-q(m)]^(n-k) φ(m) dm, over the real line.

Likewise P(D≥k) = ∫ BinomialSF(k-1;n,q(m)) φ(m) dm.

## 3. Conditional expectation, variance and default correlation

The tower property gives E[D] = E[E[D|M]] = n E[q(M)] = np, since E[q(M)] = P(I_i=1)=p. Independence is not required for linearity of expectation.

The law of total variance gives

Var(D) = E[Var(D|M)] + Var(E[D|M])
       = n E[q(M)(1-q(M))] + n² Var(q(M))
       = np(1-p) + n(n-1)(E[q(M)²]-p²).

For i≠j, E[I_i I_j | M] = q(M)² by conditional independence. Hence Cov(I_i,I_j) = E[q²]-p² = Var(q). The binary default correlation is

Corr(I_i,I_j) = Var(q(M)) / [p(1-p)].

`joint_default_probability` integrates q² against φ; `theoretical_variance` implements the covariance formula. At ρ=0.2 the indicator correlation is only about 0.03572, yet there are 999,000 ordered distinct borrower pairs, making the covariance term large. For example, Var(D) ≈ 719.08 instead of 19.6. At ρ=0, q(M)=p is constant and the covariance disappears.

For a Gaussian pair the derivative of the joint lower-tail probability Φ₂(c,c;ρ) with respect to ρ is the positive bivariate normal density at (c,c) (Plackett's identity); thus variance increases with ρ. This does NOT imply every threshold exceedance increases. Indeed, as ρ→1 all borrowers' defaults become identical, so D converges in distribution to n with probability p and 0 otherwise. For any fixed integer threshold 1…n, its exceedance probability tends to p. The tested 50-default exceedance peaks at 30% among the tested grid and decreases at 50%. Higher variance and stronger upper-tail risk are compatible with many near-zero outcomes.

## 4. Monte Carlo and uncertainty

For R independent portfolio draws D_1,…,D_R, the sample mean estimates E[D], and the empirical PMF is the fraction of scenarios at each integer count. `total_defaults` uses `np.bincount`. `distribution_stats` computes plug-in moments (variance denominator R), and quantiles use the smallest integer with empirical CDF at least α.

Mean standard error = s/sqrt(R), where s² uses denominator R-1. An approximate 95% interval is estimate ± 1.96 SE. For variance, the asymptotic SE is sqrt((μ4-σ⁴)/R), with μ4 the fourth central moment, estimated from the sample; for SD, the delta method divides this SE by 2s. These are large-sample approximations, not exact intervals. Quantile intervals use binomial rank bounds: if B~Binomial(R,α), take order statistics with ranks floor(B's 2.5th percentile) and its 97.5th percentile + 1 (clamped using support endpoints). The construction is conservative at discrete atoms. Intervals are pointwise, not simultaneous.

For θ=P(D≥k), the hit indicators across scenarios are iid Bernoulli(θ), so H~Binomial(R,θ), θ_hat=H/R and SE≈sqrt(θ_hat(1-θ_hat)/R). The plug-in SE is zero for zero hits and is misleading alone. Use exact two-sided 95% Clopper–Pearson bounds based on beta quantiles: lower=Beta^{-1}(.025;H,R-H+1), upper=Beta^{-1}(.975;H+1,R-H), replacing endpoints by 0 or 1 when necessary. If H=0, upper=1-.025^(1/R)≈3.689/R. Zero observations do not establish a zero event probability.

The law of large numbers establishes convergence of sample averages; the CLT gives typical absolute error proportional to R^{-1/2}. Relative tail error scales approximately as 1/sqrt(Rθ) when θ is small. For independent defaults, θ=P(D≥50)≈7.8847e-9, so one million simulations have expected hits only 0.00788. Ordinary MC is not suitable for that tail. Use exact binomial calculations, quadrature for dependent models, or an advanced rare-event sampling method in future work.

## 5. Financial loss

Assume constant exposure EAD=$100,000 and LGD=0.60. Set a=EAD×LGD=$60,000, L=aD. Then E[L]=a np=$1.2M and Var(L)=a² Var(D). Define unexpected loss as SD(L)=a SD(D). Other finance conventions use VaR minus expected loss, which is not the definition used here. All losses are nominal one-year principal credit losses; there is no discounting or migration model.

VaR_α(L)=inf{l:F_L(l)≥α}. For positive constant a, VaR_α(L)=a VaR_α(D). VaR is a quantile, not a maximum loss. Strict exceedance P(L>x)=P(D≥floor(x/a)+1); non-strict P(L≥x)=P(D≥ceil(x/a)). Distinguish these when the loss threshold is a multiple of a.

Expected Shortfall is the mean of the worst 1-α fraction in probability mass, ES_α(L)=(1/(1-α))∫_α^1 VaR_u(L)du. For a discrete distribution with q=VaR_α(L), the mass above q is at most 1-α and the remainder must be taken from the atom at q. Thus

ES_α(L) = [E(L 1{L>q}) + q(1-α-P(L>q))]/(1-α)
        = q + E[(L-q)_+]/(1-α).

`get_var` uses the cumulative PMF, and `expected_shortfall` uses the second expression. It is not generally correct to use E[L|L≥q] because that includes the entire atom at q. For P(L=0)=.90, P(L=1)=.08 and P(L=2)=.02, VaR_95=1 and ES_95=(.02×2+.03×1)/.05=1.4. The approximate MC ES SE uses the sample SD of (L-q)_+ divided by (1-α)sqrt(R); it assumes a locally stable quantile and may not describe uncertainty accurately at a quantile boundary.

## 6. Integration and validation

`theoretical_pmf` uses Gauss-Legendre quadrature over [-12,12], with 1,024 nodes in the production run. Since the conditional mass or survival probability lies between zero and one, omitted absolute mass is bounded by P(|M|>12)≈3.55e-33. This absolute truncation bound is not a universal relative-error guarantee for exceptionally small probabilities. At ρ=0 use the exact binomial directly, including tails smaller than the truncation bound. Check the PMF against 512 and 2,048 nodes, independent adaptive quadrature of the conditional survival functions, and the separate covariance-integral variance formula. These are numerical cross-checks, not rigorous floating-point error bounds. An initial 512-node run failed a relative tail tolerance at ρ=.5; 1,024 nodes resolved it.

Compare simulated and theoretical means/variances through standardized differences (estimate-theory)/SE, not exact equality. Check probability mass, means, variance and tails with unit tests. `convergence_check` uses five seeds for each of ρ=0,.2,.5 and nested sample sizes 100 to 1,000,000. A sequence of errors need not decrease monotonically. `plot_results` visualizes PMFs, loss exceedances and risk metrics; the CSVs retain full distributions even when plots zoom in.

## 7. Explaining the code in an interview

Start from Bernoulli variables; derive the binomial model. Introduce M as shared economic variation and show why q(m) follows from the Gaussian CDF. Explain conditional independence and how one binomial draw replaces 1,000 individual shocks. Use total variance to isolate covariance from the independent baseline. Explain exact integration as a deterministic benchmark and confidence intervals as sampling uncertainty, especially zero events. Finally turn counts into dollar losses and explain why VaR and discrete ES diverge from expected loss. You should be able to reproduce these derivations without looking at the code and change assumptions yourself before claiming the project on a résumé.
