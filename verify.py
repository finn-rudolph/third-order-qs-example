"""Verify the closed axis, then the third-order Boozer and MHD equations.

The symbolic calculation uses homogeneous polynomials in u = r cos(alpha)
and v = r sin(alpha). Entry j of each list is the entire degree-j term,
including its powers of u and v. Vectors use the ordered frame (t, n, b).
"""

import sympy as sp

from axis import verify_axis

# k denotes curvature. Treat k and m as variables so that the calculation
# works for the whole family, independently of the numerical closure test.
A, nu, k, m, u, v = sp.symbols("A nu k m u v")
q = u**2 + v**2  # r^2 = 2 psi
h = k**2
J = A * nu**2
D = nu**2 / A
U = u**3 - 3 * u * v**2
V = 3 * u**2 * v - v**3


def reduce_axis(expr):
    """Use m^2 = 2 A h - h^2 - 1 to leave at most one power of m."""
    result = 0
    for (power,), coeff in sp.Poly(expr, m).terms():
        pairs, odd = divmod(power, 2)
        result += coeff * m**odd * (2 * A * h - h**2 - 1) ** pairs
    return sp.expand(result)


def check(name, degree, expr):
    residual = reduce_axis(expr)
    if residual != 0:
        raise ArithmeticError(f"{name}, degree {degree}: residual {residual}")


def angle(expr):
    """Partial derivative in alpha at fixed r and ell."""
    return u * expr.diff(v) - v * expr.diff(u)


def arclength(vector):
    """Differentiate the components and the Frenet frame at fixed u, v."""
    dk = nu * m / k
    dm = 2 * nu * (A - h)
    torsion = -nu / h
    frame_rotation = sp.Matrix([torsion, 0, k])
    return dk * vector.diff(k) + dm * vector.diff(m) + frame_rotation.cross(vector)


def product(f, g, n):
    """Degree n of the product of two scalar series."""
    return sum(f[i] * g[n - i] for i in range(n + 1))


def flux_derivative(profile):
    # For a flux function the odd terms vanish. Since q = 2 psi,
    # differentiating a term of degree j multiplies it by j/q.
    return [sp.cancel(2 * profile[2] / q), 0, sp.cancel(4 * profile[4] / q), 0]


def displacements():
    """The three terms of x - Gamma and a slot for the auxiliary quartic."""
    H = m * U + h * V
    w2 = (v**2 - u**2) / 4
    X3 = (
        4 * nu**2 * (h * U - m * V) + (2 - 4 * J) * U - 3 * (3 * J + 4 - 2 * D) * q * u
    ) / 48
    Y3 = (
        4 * nu**2 * V + 4 * (2 - D) * H + 3 * (J + 2 - 2 * D) * q * (m * u + h * v)
    ) / 48
    Z3 = nu * (H + 4 * A * v**3) / 12
    return [
        sp.zeros(3, 1),
        sp.Matrix([0, u / k, (m * u + h * v) / k]),
        sp.Matrix([0, w2 / k, (m * w2 - h * u * v / 2) / k]),
        sp.Matrix([Z3, X3 / k, Y3 / k]),
        sp.zeros(3, 1),
    ]


def derivatives(x, omega):
    # E = x_ell includes Gamma' = t. W follows a field line at fixed r.
    E = [sp.Matrix([1, 0, 0])] + [arclength(term) for term in x[1:]]
    W = [E[j] + omega[0] * angle(x[j]) for j in range(5)]
    for j in range(3, 5):
        W[j] += omega[2] * angle(x[j - 2])
    return E, W


def verify_expansion():
    # The six congruent arcs give g = L/(2 pi) = 3/(2 nu).
    # In the coordinates (psi, alpha, ell), alpha = vartheta - N phi,
    # the rate of change of alpha along a field line is (iota - N)/g.
    N = -3
    g = 3 / (2 * nu)
    iota0 = -sp.Rational(3, 2)
    iota2 = 3 * q / 8
    omega = [(iota0 - N) / g, 0, iota2 / g, 0, 0]

    # The field strength depends only on u and q. We choose zero quartic
    # terms in the strength and pressure for the auxiliary calculation.
    b = [
        1,
        u,
        u**2 / 2 + (1 + J) * q / 4,
        u**3 / 6 + (2 - 3 * J + 2 * D) * q * u / 16,
        0,
    ]
    p_psi = -J / 2  # p = p0 - J q/4
    I_flux = [0, 0, 0, 0, A * nu * q**2 / 8]  # Toroidal current function I

    # F = (G + iota I)/g. Its quartic term follows from the mean force
    # balance equation. G_hat = (G + N I)/g is the coefficient of d ell.
    F = [1, 0, J * q / 4, 0, J * (2 - J) * q**2 / 32]
    G_hat = [F[j] - product(omega, I_flux, j) for j in range(5)]

    # S is the coordinate Jacobian. Solve S b^2 = F degree by degree,
    # using b(0) = 1. We will check the determinant independently below.
    b_squared = [product(b, b, j) for j in range(5)]
    S = [1]
    for j in range(1, 5):
        known = sum(b_squared[i] * S[j - i] for i in range(1, j + 1))
        S.append(sp.expand(F[j] - known))

    # K is the coefficient of d psi in B . dx. Choose the solution with
    # zero angular mean and no ell dependence at fixed alpha.
    K = [
        sp.S.Zero,
        A * nu * v,
        -A * nu * u * v / 2,
        -nu * v * ((99 * A**2 - 18) * nu**2 * q + 30 * A * u**2 + 62 * A * v**2) / 144,
    ]
    K_alpha = [angle(term) for term in K]
    G_psi = flux_derivative(G_hat)
    I_psi = flux_derivative(I_flux)
    for j in range(4):
        check(
            "force balance",
            j,
            product(omega, K_alpha, j)
            - G_psi[j]
            - product(omega, I_psi, j)
            - p_psi * S[j],
        )
    print("PASS  Force balance in Boozer coordinates")

    x = displacements()
    E, W = derivatives(x, omega)
    # Compute the speed along the field from the geometry. Its coefficients
    # should contain neither k nor m, even though the displacement does.
    speed = [1, -u, (u**2 - v**2) / 4, -U / 24 + (4 + 7 * J - 2 * D) * q * u / 16]
    for j in range(4):
        norm_squared = sum(W[i].dot(W[j - i]) for i in range(j + 1))
        check("speed from geometry", j, norm_squared - product(speed, speed, j))
        check("field strength", j, product(b, speed, j) - F[j])
    print("PASS  Quasisymmetric field strength through degree three")

    # The next three residuals use the current x, E and W. Recompute the
    # derivatives whenever we determine another component of x[4].
    def radial(j):
        lhs = sum(i * W[j - i].dot(x[i]) for i in range(1, j + 1))
        return lhs - (q * product(K, S, j - 2) if j >= 2 else 0)

    def longitudinal(j):
        lhs = sum(W[j - i].dot(E[i]) for i in range(j + 1))
        return lhs - product(G_hat, S, j)

    def jacobian(j):
        # The u and v derivatives each lower the degree by one.
        det = sum(
            x[a].diff(u).cross(x[b].diff(v)).dot(E[j + 2 - a - b])
            for a in range(1, j + 2)
            for b in range(1, j + 3 - a)
        )
        return det - S[j]

    # Radial differentiation requires one extra degree of the position.
    # In order, the unknown components enter these equations as
    # 4 x4_t, -2 k x4_n, and (partial_v x4_b)/k. The last equation
    # leaves a free multiple of u^4, which we set to zero.
    x[4][0] = -reduce_axis(radial(4)) / 4
    E, W = derivatives(x, omega)
    x[4][1] = reduce_axis(longitudinal(4)) / (2 * k)
    x[4][2] = sp.integrate(-k * reduce_axis(jacobian(3)), v)
    E, W = derivatives(x, omega)

    # Check every coefficient again with the completed displacement,
    # including the independent angular equation.
    for j in range(1, 5):
        check("r B . x_r", j, radial(j))
        lhs = sum(W[j - i].dot(angle(x[i])) for i in range(1, j + 1))
        check("B . x_alpha", j, lhs - product(I_flux, S, j))
    for j in range(5):
        check("B . x_ell", j, longitudinal(j))
    for j in range(4):
        check("Jacobian", j, jacobian(j))
    print("PASS  Covariant components and coordinate Jacobian")


if __name__ == "__main__":
    verify_axis()
    verify_expansion()
