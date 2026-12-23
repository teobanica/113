"""Exact algebra in Sections 7 and 8. This does not replace the analytic estimates."""
from sympy import symbols, simplify, diff, Rational, log

def check(expr):
    assert simplify(expr) == 0, expr


# Here h, w, a are alpha, beta, theta in Section 7.
# Second derivative of the kinetic energy after transport at unit mass.
s, h, Y, Yp, w, t, z = symbols("s h Y Yp w t z")
J = 1+s*Y
kin = (h/J + s*Yp/(2*J**2))**2/2
raw = diff(kin,s,2).subs(s,0)
check(raw - (3*h**2*Y**2-3*h*Y*Yp+Yp**2/4))
# Integrate the derivative of rho*h*Y**2, divided by rho.
total = (w-2*h**2)*Y**2 + 2*h*Y*Yp
check(raw + 3*total/2 - (3*w*Y**2/2 + Yp**2/4))
check(diff(s*(1+s)*t/(2*J),s,2).subs(s,0) - (t-t*Y))

# Supersolution f = h+a*tail with tail = integral_z^infinity t.
a, tail = symbols('a tail')
f = h+a*tail
def derivative(F):
    return (diff(F,h)*w + diff(F,w)*(2*h*(w+2*t)-2*z)
            - diff(F,t)*2*h*t - diff(F,tail)*t + diff(F,z))
Lf = -derivative(derivative(f))+2*h*derivative(f)+(4*t-2*w)*f
check(Lf - (2*(z-h*w)-4*a*h*t + a*(4*t-2*w)*tail))
check(derivative(w-2*t-2*h*h) - (-2*z+8*h*t-2*h*w))
check(derivative(w-3*t-h*h) - (-2*z+10*h*t))

# Completions of squares, using D(Z)=d, N(Z)=P and C(X,Z)=6N(X).
B, D, N, d, P = symbols('B D N d P', positive=True)
C = B - 8*D**2/d
CXZ = 6*D+4*N+2*(D+N)-8*D
check(CXZ - 6*N)
CZ = CXZ.subs({D:d,N:P})
check(P-N+B/4-5*P/6 - ((C-2*CXZ/3+CZ/9)/4+2*D**2/d))
check(P-N+6*N**2/(4*P)-5*P/6 - 3*(N-P/3)**2/(2*P))

# Leading terms of the two losses and minimum of their sum.
R, y = symbols('R y',positive=True)
lam = 2*R**3/3
check(Rational(8,5)*log(R)/(3*lam*R**2)*2*R - Rational(8,5)*log(R)/R**4)
spin = 4*Rational(4,3)*Rational(3,1750)
check(spin - Rational(8,875))
H = 1/(5*y) + spin*y
yc = (Rational(175,8))**Rational(1,2)
check(diff(H,y).subs(y,yc))
check(H.subs(y,yc)**2 - 4*Rational(8,4375))
print("Transport, supersolution, square completions and asymptotic constants verified.")
