"""Reproduce the two-sided harmonic bounds and the finite-density comparison.
Exact rational calculations concern the limiting functional only.
"""
from fractions import Fraction as F
from math import hypot, sqrt
from sodium import solve, RATIO


# Even polynomials have coefficients ordered by increasing powers of x^2.
def multiply(*ps):
    result = [F(1)]
    for p in ps:
        prod = [F(0)] * (len(result)+len(p)-1)
        for i, a in enumerate(result):
            for j, b in enumerate(p):
                prod[i+j] += a*b
        result = prod
    return result


def integral(*ps):
    return sum(2*c / (2*i+1) for i, c in enumerate(multiply(*ps)))


rho = [F(3,4), -F(3,4)]
Y = [-F(33,2800), F(3,40), -F(3,80)]
Z = [2*Y[1], 4*Y[2]]  # Y'(x) = x Z(x)
U = integral(rho, [0,1], Z, Z)
V = integral(rho, rho, Y, Y)
assert integral(rho, Y) == 0
assert integral(rho, rho) == F(3,5)
assert integral(rho, rho, Y) == -U == -F(3,1750)
assert V == F(4779,87587500) and V/U == F(1593,50050)
print("U, V, V/U:", U, V, V/U)

r = F(376,10532)
assert abs(float(r) - RATIO) < 1e-16
kap3 = (F(3,8)/r)**3 / (6**4)
kl, kh = F(96342,100000), F(96343,100000)
assert kl**3 < kap3 < kh**3
lo = F(6,5) - 2*U/kl
hi = F(6,5) - 2*U/(kh+V/U)
assert F(119644,100000) < lo < hi < F(119656,100000)
print("kappa =", float(kap3)**(1/3))
print("outward bracket for 2 B_2:", float(lo), float(hi))

q = solve(2, 4, h=.00125)
a, b = 1.2-q['A'], q['A']-q['Q']
print("finite-density Q, envelope:", q['Q'], q['A'])
print("two contributions and share of first:", a, b, a/(a+b))
print("gamma shift:", q['gamma'] - RATIO**.5)
print("spin-speed change relative to 0.61 (rounded inputs):", .641/.61-1)
print("ratio of fitted central speeds:", .70/3.23)
print("first-order uncertainty assuming zero covariance:", .70/3.23 * hypot(.04/.70, .18/3.23))

# Section 10. Bounds in the timing plot use the central scattering lengths.
low = sqrt(RATIO)
high = sqrt(RATIO*(6-RATIO)/5)
assert .18894 < low < q["gamma"] < high < .20637
print("Harmonic band in the speed ratio:", low, high)
print("Plot coordinates of the band:", 100*(low-.16), 100*(high-.16))
