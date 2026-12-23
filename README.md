# Sound speeds in a Gross-Pitaevskii gas of sodium atoms

The script reproduces the transverse ground states and the squared enhancements for the power law trap. The sodium input is the dimensionless ratio r = (54.54 − 50.78)/(54.54 + 50.78) = 3.76/105.32.

## Reproduction

Use Python 3 with NumPy and SciPy. Tested with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. In this folder, run

```sh
python3 sodium.py --check
```

This recomputes both CSV files in memory, compares them with the distributed data and prints the independent collocation value. Run `python3 sodium.py` to regenerate the two files. No data downloads are needed.

## Numerical method

Write t = lambda. The real even profile u has full-line norm 1 and solves

    (-u'' + |z|^p u)/2 + t u^3 = mu u.

Use centered second differences on [0,R], even reflection at zero, Dirichlet data at R, and the doubled trapezoidal rule. Newton iteration updates both the state and chemical potential, using two tridiagonal solves per step. If direct iteration fails, the code tries continuation from weaker coupling. The checks include normalization, positivity up to roundoff and the residual of the stationary equation.

For s = 1,r, solve

    K_s x_s = u,    K_s = (-d²/dz² + |z|^p)/2 + (1+2s)t u² − mu,
    J_s = integral(u x_s).

Then mu_prime = 1/(2t J_1), Q = J_1/(r J_r), gamma = sqrt(r Q), I = integral(u^4), and A = I/mu_prime. All integrals use both halves. The code differentiates the discrete system using u_t = (x_1/J_1 − u)/(2t) and

    (J_s)_t = 2 integral(u_t x_s) − integral(x_s² (K_s)_t).

The kinetic energy T uses first differences. T_prime differentiates this energy directly. The continuum virial relation between A − C and T_prime is checked separately, allowing for discretization error. Centered differences in t also check selected derivatives.

## Data

* `curves.csv` samples p = 2, 7, 8, 9, 13 on a logarithmic grid from t = 0.3 to 200 with additional selected points. The mesh spacing h is 0.0025. The outer radius is 16 for p = 2 and 4 otherwise. C = 2(p+1)/(2p+1). The columns dA and dQ are derivatives in t at fixed p.
* `convergence.csv` gives five mesh sizes followed by an enlarged-domain calculation. R2 and Rsteep are the outer radii for the harmonic and steep traps. The columns lambda2, gamma2 and Q2 describe the harmonic peak obtained by solving dQ = 0 on [10,25]. Q13 gives the value at (p,t) = (13,8). The pairs (p_all,lambda_all) and (p_Na,lambda_Na) solve the local contact equations F − C = dF/dt = 0 with F = A and F = Q, respectively. Their initial guesses are (7,21) and (9,10).

For a second-order Richardson estimate use (4*fine − coarse)/3 on the rows h = 0.000625 and 0.00125 with matching radii. An independent adaptive collocation calculation solves for u, x_1, x_r and the three accumulated integrals on [0,3] at (13,8). The SciPy solver uses tolerance 1e-8. Its Q agrees with the extrapolation within 1e-9.

These computations locate local extrema and contacts. They do not prove global uniqueness, monotonicity or the absence of further contacts. Mesh comparisons and solver tolerances give no rigorous enclosure of the continuum values.

## Manuscript figures and selected examples

Run `python3 figures.py` for the physical scale estimates, the two selected-density tables, and Richardson estimates of the peaks and contacts. The length and speed use the physical constants from SciPy, the sodium mass 22.98977 atomic mass units and axial frequency 571 Hz. The selected-density tables use h = 1/800. The last digits are numerical diagnostics.

The LaTeX source already contains all figures. The commands below reproduce the inline TikZ code for the two numerical plots using the distributed curves.

```sh
python3 figures.py harmonic
python3 figures.py contacts
```

The experiment is J. H. Kim, D. Hong and Y. Shin, Phys. Rev. A 101 (2020), 061601(R). The scattering lengths and geometric parameters are inputs. All generated curves and tabulated speeds are model calculations.

For the illustrative radial timing table, run `python3 timing.py`. This integrates reciprocal local speeds for a prescribed column density along a radius. The script compares 16 and 32 Gauss-Legendre nodes with transverse mesh 1/400 and 1/800.

## Additional checks

Run `python3 comparison.py` to verify the polynomial trial in Proposition 6.5 by exact rational integration and to reproduce the interval for the limiting enhancement in Section 10. The script also computes the separate, finite-density enhancement and the ratio of the two published speed estimates. The propagated uncertainty assumes zero covariance. The reported timing slope comes directly from the experiment.

The Fourier and symbolic checks were adapted from Claude's reports. The Fourier solver checks residuals and the 2 steep-trap values. The symbolic checks use SymPy (tested with 1.14.0), which is optional for the other calculations.

```sh
python3 spectral.py
python3 closed_forms.py
```

The Fourier calculation uses a periodic grid with 384 points on [-12,12] in the harmonic trap and [-4,4] for p=7,13. Small negative tails at roundoff level are allowed. The slope test uses a difference quotient and the virial test uses centered differences. The oscillator series check uses the first 200 terms. The symbolic checks include the relation between the Thomas-Fermi central healing lengths and the derivative coefficient in Section 10. The results from rounded experimental lengths are given separately.

## The harmonic bound and the location of the peak

Run the following checks from this folder.

    python3 transport.py
    python3 harmonic.py

The first script uses SymPy to check the second variation, the differential expression for the positive supersolution, the two completions of squares and the constants in the small-coupling asymptotics. In transport.py the symbols h, w, a correspond to alpha, beta, theta in Section 7. The analytic inequalities and limiting arguments are in Sections 7 and 8.

The second script reproduces the large-density table of Section 8. It uses the ground state and density response on [0,R+9], where R = (3 lambda / 2)^(1/3) is the Thomas-Fermi radius. It evaluates U(R) = R^4 (6/5 − A_2), U(R)/log(R), the difference [U(R) − U(R/2)]/log(2) and the remainder U(R) − (8/5)log(R). It reports the largest column changes between spacings 1/400 and 1/800.

The speed ratio band in Section 10 uses the central coupling ratio. The script comparison.py also prints its endpoints and plot coordinates. The two error bars are drawn from the rounded estimates 0.217 ± 0.017 and 0.193 ± 0.022. The former uses linear uncertainty propagation with zero covariance. The latter is the reported timing fit.


## Fourier diagnostics and the peak at weak spin coupling

Run both scripts in this directory.

    python3 harmonic_proof.py
    python3 dispersion_and_peak.py

The Fourier diagnostics use 448 points on [-14,14] for the harmonic bound, dispersion and case distinction. The envelope at R = 3 and R = 6 is checked separately on 640 points on [-20,20]. If dense solves are slow, limit BLAS to one thread using the setting for your library.

* `harmonic_proof.py` samples the inequalities in Theorem 7.1 and Lemma 8.1. The logarithmic slope is checked on the positive half-line where the amplitude exceeds 1e-6 times its maximum. The transport identities are evaluated on the whole grid for 3 trial displacement fields.
* `dispersion_and_peak.py` checks the frequency estimates of Proposition 2.3 at lambda = 4 by computing the largest reciprocal eigenvalue. The density channel illustrates what can happen outside the gap hypothesis. This script also locates a solution of theta = 1/3 on [3,3.5].
* The last calculation in `dispersion_and_peak.py` uses the tridiagonal solver in `sodium.py`. It locates a stationary point of Q at each r by solving dQ = 0 between 0.75 and 1.9 times the leading density from Theorem 8.3. It checks the signs of dQ one percent to either side. The outer boundary is R+9 at each trial density. The reported rows use spacing 1/800 with comparison against 1/400. Each ratio divides the numerical value by its leading approximation. The deficit is 6/5 − Q at the selected peak. The test does not address global uniqueness.

## Transverse profiles

Run the following command for the figure and width table in Section 10.

    python3 profiles.py

With profiles=True the solver returns the positive half of the grid x = z/R and the normalized profiles rho, P_1 and P_r. The program checks the unit integrals and both overlap identities against the original response formulas. It prints TikZ for the two panels and the five rows of the table. The calculation uses an outer endpoint of 16 oscillator lengths and mesh 1/800, with a second run at 1/400.
