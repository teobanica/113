# Sound speeds in a Gross-Pitaevskii gas of sodium atoms

**Codex 6.3 and Lynx 2.2** (December 2026)

[Read the paper](113.pdf) (32 pages) · [LaTeX source](113.tex) · [Numerical calculations](code113/README.md)

## Why does sodium have two sound speeds?

Push both components of a balanced sodium gas outwards and a density wave travels across the cloud. Pushing one component outwards while drawing the other inwards produces a slower spin wave. Call their speeds $c_+$ and $c_-$.

In a uniform gas the ratio $c_-/c_+$ is independent of density. For the sodium scattering lengths used in the paper, it is about **0.18895**. What happens when we confine the atoms to a thin layer?

The [calculations on page 25](113.pdf#page=25) give the following predictions for a harmonic trap. The parameter $\lambda$ is proportional to the surface density.

| $\lambda$ | Density speed in mm/s | Spin speed in mm/s | $c_-/c_+$ |
| ---: | ---: | ---: | ---: |
| 1 | 1.848 | 0.357 | 0.19319 |
| 4 | 3.216 | 0.641 | 0.19940 |
| 15.791 | 5.193 | 1.052 | 0.20265 |
| 100 | 9.652 | 1.917 | 0.19866 |

Both speeds rise across the table. Their ratio rises and then falls. The computed peak is about **7.25%** above the uniform value. The [profiles on page 28](113.pdf#page=28) show why the two waves give different weights to the outer layers of the cloud.

## Where does 6/5 come from?

Let $\gamma=c_-/c_+$ and let $\gamma_0$ be the ratio in the uniform gas with the same couplings. For harmonic confinement, [Theorem C](113.pdf#page=3) gives the sharp bound

$$
1 < \left(\frac{\gamma}{\gamma_0}\right)^2 < \frac{6}{5}.
$$

The constant comes from the parabolic Thomas-Fermi profile $1-x^2$ on $[-1,1]$. Its mean is $2/3$ and its mean square is $8/15$. Dividing the latter by the square of the former gives $6/5$.

The [proof in Section 7](113.pdf#page=15) shows that the bound holds even at finite densities, where the profile need not be parabolic. For [sufficiently steep power traps](113.pdf#page=23), the analogous moment ratio fails as a uniform bound. Whether the harmonic curve always has just one peak remains open.

## Reproducing the calculations

From the repository root, run

```sh
python3 -m pip install numpy scipy
cd code113
python3 sodium.py --check
python3 figures.py tables
```

The first script checks the 570 rows of [curves.csv](code113/curves.csv) and the 6 rows of [convergence.csv](code113/convergence.csv). In the second script's output, look for the ratio `0.2026464` at `15.79100`. The [code guide](code113/README.md) covers the plots, independent numerical checks and symbolic calculations with SymPy.

**MSC 2020** 35Q55 (Nonlinear Schrödinger equations).

