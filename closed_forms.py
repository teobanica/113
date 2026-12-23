# Independent check by Claude.
"""Symbolic checks of closed forms in the sodium manuscript: virial identity, Thomas-Fermi moments,
the d-dimensional ratio, the primitive G and the coefficient of Proposition 6.4,
and the harmonic oscillator sum of Proposition 4.2."""
import sympy as sp
p, d, x, lam = sp.symbols('p d x lambda', positive=True)
# virial: from 2pE = 2(p+2)T + (p+1) lam I, E' = I/2, mu = E + lam I/2
I, Ip = sp.symbols('I Ip')
mup = I + lam*Ip/2
Tp = (p*I - (p+1)*(I + lam*Ip))/(2*(p+2))
print("virial identity:", sp.simplify(I/mup - 2*(p+1)/(2*p+1) - 2*(p+2)*Tp/((2*p+1)*mup)) == 0)
# moments of Y = 1-t^p with law d t^(d-1) on [0,1]
t = sp.symbols('t', positive=True)
EY = sp.integrate(d*t**(d-1)*(1-t**p), (t, 0, 1)); EY2 = sp.integrate(d*t**(d-1)*(1-t**p)**2, (t, 0, 1))
print("E(Y^2)/E(Y)^2 = 2(p+d)/(2p+d):", sp.simplify(EY2/EY**2 - 2*(p+d)/(2*p+d)) == 0)
# Proposition 6.4
b = 2*p/(p+1); rho0 = (1 - x**p)/b; J = (p+1)/(2*p+1)
G = x*(1 - x**p)**2/(b**2*(2*p+1))
print("G' = rho0(rho0-J):", sp.simplify(sp.diff(G, x) - rho0*(rho0 - J)) == 0)
for pv in [1, 2, sp.Rational(1, 2), 3, 8]:
    val = 2*sp.integrate((G**2/rho0).subs(p, pv), (x, 0, 1))
    claim = ((p+1)**2/(6*(2*p+1)**2*(p+3)*(2*p+3))).subs(p, pv)
    print(f"  p={pv}: int G^2/rho0 = {sp.nsimplify(val)}  claimed {claim}  equal: {sp.simplify(val-claim)==0}")
# Proposition 4.2: D_2/I_0^2 = sum binom(2j,j)/(2j 16^j) = log(4/(2+sqrt3))
j = sp.symbols('j', integer=True, positive=True)
S = sp.N(sp.Sum(sp.binomial(2*j, j)/(2*j*16**j), (j, 1, 200)).doit(), 20)
print("D_2/I_0^2 =", S, " log(4/(2+sqrt3)) =", sp.N(sp.log(4/(2+sp.sqrt(3))), 20))
print("initial slope coefficient sqrt(2/pi) log(8-4 sqrt3) =", sp.N(sp.sqrt(2/sp.pi)*sp.log(8-4*sp.sqrt(3)), 12))

# Additional checks from Claude. The critical constants for Theorem 8.3
# are in transport.py. comparison.py verifies U, V and normalization.
x = sp.symbols('x', real=True)
rho = sp.Rational(3, 4)*(1 - x**2)
G2 = sp.integrate(rho*(rho-sp.Rational(3,5)), (x, 0, x))
Y = 3*x**2/40 - 3*x**4/80 - sp.Rational(33, 2800)
assert sp.simplify(sp.diff(Y, x)*rho - G2) == 0
print("Proposition 6.5: rho Y' = G verified.")

# Harmonic Thomas-Fermi central density, in oscillator units.
R, r = sp.symbols('R r', positive=True)
kappa = 1/(2*sp.Rational(4,3)*r*R**4)
xi_spin_sq = 1/(r*R**2)
assert sp.simplify(kappa - sp.Rational(3,8)*xi_spin_sq/R**2) == 0
for label, ratio, radius_ratio in (
        ('spin', sp.Rational(376,10532), sp.Rational(26,16)),
        ('density', sp.Integer(1), sp.Rational(5,16))):
    result = kappa.subs({R:6**sp.Rational(1,3), r:ratio})
    rounded = sp.Rational(3,8)*radius_ratio**2
    print(label, "coefficient at lambda=4:", sp.N(result,8),
          "using rounded lengths:", sp.N(rounded,8))
