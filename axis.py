"""Certify a closed, embedded magnetic axis and compute its helicity.

We use a parallel (Bishop) frame. All enclosures, including those for the
parameter derivatives and integration errors, use Arb real ball arithmetic.
"""

from flint import arb, arb_mat, ctx


def require(condition, message):
    # Arb comparisons are true only if the entire interval passes the test.
    # An inconclusive enclosure must fail, even under python -O.
    if not condition:
        raise ArithmeticError(message)


def integrate(a, b, *, steps, order, sensitivities):
    """Enclose the state at equally spaced points from t = 0 to pi/2.

    The rows are X, T, E1, E2, followed optionally by their derivatives
    with respect to a and b. Here t = nu*ell and X = nu*(Gamma-Gamma(0)).
    """
    require(0 < b < 1 and b < a < 3, "Parameters outside the integration bounds")
    initial = [[0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]]
    if sensitivities:
        initial += [[0, 0, 0]] * 8
    state = arb_mat(initial)
    rows = len(initial)
    zero = arb_mat(rows, 3)
    dt = arb.pi() / (2 * steps)
    ratio = 2 * dt
    require(ratio < 1, "Step too large for the Taylor bound")

    # On a complex disk of radius 1/2 the ODE matrix has infinity norm
    # below 12. Cauchy's estimate bounds the omitted Taylor coefficients
    # by a geometric series, relative to the starting size of the state.
    tail = arb(6).exp() * ratio ** (order + 1) / (1 - ratio)

    def matrix(cosine, sine, constant):
        # One Taylor coefficient of the system Y' = M(t) Y.
        # X' = T, T' = a cos(t) E1 - b sin(t) E2,
        # E1' = -a cos(t) T, E2' = b sin(t) T.
        mat = arb_mat(rows, rows)
        for i in range(0, rows, 4):
            mat[i, i + 1] = constant
            mat[i + 1, i + 2] = a * cosine
            mat[i + 2, i + 1] = -a * cosine
            mat[i + 1, i + 3] = -b * sine
            mat[i + 3, i + 1] = b * sine
        if sensitivities:
            # The extra blocks implement (Y_a)' = M Y_a + M_a Y,
            # and likewise for b. The initial conditions are fixed.
            mat[5, 2], mat[6, 1] = cosine, -cosine
            mat[9, 3], mat[11, 1] = -sine, sine
        return mat

    arc = [state]
    for j in range(steps):
        sine, cosine = (j * dt).sin_cos()
        matrices = []
        coeff = [state]
        for n in range(order):
            matrices.append(matrix(cosine, sine, int(n == 0)))
            # (n+1) Y_{n+1} = sum_{i=0}^n M_i Y_{n-i}.
            rhs = sum((matrices[i] * coeff[n - i] for i in range(n + 1)), zero)
            coeff.append(rhs / (n + 1))
            sine, cosine = cosine / (n + 1), -sine / (n + 1)

        size = max(abs(x).upper() for x in state.entries())
        state = coeff[-1]
        for term in reversed(coeff[:-1]):
            state = term + dt * state
        # Enclose the remainder at every step so later steps propagate it.
        state += arb_mat(rows, 3, [arb(0, size * tail)] * (3 * rows))
        arc.append(state)
    return arc


def closure(a, b):
    """Return the two closing residuals and their 2 by 2 Jacobian."""
    arc = integrate(a, b, steps=16, order=100, sensitivities=True)
    rows = arc[-1].tolist()
    X, _, _, d = rows[:4]
    # The principal normals at t=0 and pi/2 are e1 and -d. Use d as
    # the direction of the second line so that the target cosine is +1/2.
    residual = arb_mat([[-X[1] * d[2] + X[2] * d[1]], [d[0] - arb(1) / 2]])
    jac = arb_mat(2, 2)
    for col, offset in enumerate((4, 8)):
        dx, _, _, dd = rows[offset : offset + 4]
        jac[0, col] = -dx[1] * d[2] - X[1] * dd[2] + dx[2] * d[1] + X[2] * dd[1]
        jac[1, col] = dd[0]
    return residual, jac


def certify_root():
    """Find a candidate by Newton iteration, then prove local uniqueness."""
    a, b = arb("2.3307"), arb("0.6353")
    for _ in range(4):
        residual, jac = closure(a, b)
        delta = jac.solve(residual)
        a, b = (a - delta[0, 0]).mid(), (b - delta[1, 0]).mid()

    # Start the proof afresh. The point (a,b) and preconditioner Y are
    # fixed dyadic numbers. Only the next two evaluations need to be rigorous.
    residual, jac = closure(a, b)
    Y = arb_mat(2, 2, [entry.mid() for entry in jac.inv().entries()])
    require(abs(Y.det()) > 0, "Singular preconditioner")
    radius = arb("1e-35").mid()  # A fixed dyadic radius close to 10^(-35).
    box = a + arb(0, radius), b + arb(0, radius)
    _, jac_box = closure(*box)

    # Bound the derivative and center displacement of z -> z - Y f(z).
    # In the maximum norm, strict contraction and box inclusion suffice.
    derivative = arb_mat([[1, 0], [0, 1]]) - Y * jac_box
    shift = Y * residual
    for i in range(2):
        row_sum = abs(derivative[i, 0]) + abs(derivative[i, 1])
        require(row_sum < 1, "Could not certify contraction")
        require(abs(shift[i, 0]) + radius * row_sum < radius, "Box inclusion failed")
    return box


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def cross(x, y):
    return [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]


def check_projection(a, b):
    """Prove embeddedness and count normal turns on one sixth of the axis."""
    steps = 128
    dt = arb.pi() / (2 * steps)
    arc = integrate(a, b, steps=steps, order=40, sensitivities=False)
    end, _, _, d = arc[-1].tolist()

    # At the certified root e1.d = 1/2. The two normal lines intersect
    # at O = (ox,0,0). Their common perpendicular z is a unit vector.
    z = [2 * c / arb(3).sqrt() for c in cross([1, 0, 0], d)]
    ox = end[0] - 2 * (dot(end, d) - end[0] / 2) / 3
    require(0 < ox and ox + arb.pi() / 2 < 3, "Invalid center bound")

    for i, state in enumerate(arc[:-1]):
        X, T, E1, E2 = state.tolist()
        R = [X[0] - ox, X[1], X[2]]
        s, c = (i * dt).sin_cos()
        dT = [a * c * e - b * s * f for e, f in zip(E1, E2)]

        # The projection stays in a half-plane and its azimuth increases.
        # We check the left endpoint with margins valid throughout each
        # cell, since |R'| = 1 and |(R x T)'| <= |R| |T'| < 9.
        require(-R[0] > dt, f"Half-plane test failed in cell {i}")
        require(dot(z, cross(R, T)) > 9 * dt, f"Azimuth test failed in cell {i}")

        # Components of the normal in the frame starting with z x T,
        # up to a common positive factor. Both derivatives are bounded
        # by |T''| <= a + a^2 < 12. Track a clockwise half-turn.
        x = dot(z, cross(T, dT))
        y = dot(z, dT)
        if i < steps // 4:
            margin = x
        elif i < 3 * steps // 4:
            margin = -y
        else:
            margin = -x
        require(margin > 12 * dt, f"Normal winding test failed in cell {i}")


def verify_axis():
    with ctx.workdps(100):
        a, b = certify_root()
        A = (a / b + b / a) / 2
        nu = 1 / (a * b).sqrt()
        require(abs(A - arb("1.9707331745488725")) < arb("5e-17"), "Check A")
        require(abs(nu - arb("0.8218172003859264")) < arb("5e-17"), "Check nu")
        print("PASS  Closure and local uniqueness")
        print(f"      A  = {A}")
        print(f"      nu = {nu}")
        check_projection(a, b)
        print("PASS  Embedded axis and normal winding N = -3")


if __name__ == "__main__":
    verify_axis()
