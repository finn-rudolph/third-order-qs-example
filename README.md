# A quasisymmetric near-axis expansion through third order

This repository verifies the example in *Quasisymmetric MHD equilibria with nested flux surfaces are axisymmetric*. The magnetic axis is a closed, embedded, nonplanar curve with three field periods. The magnetic field and pressure satisfy the near-axis equations through third order. The calculation concerns Taylor coefficients and makes no claim of an exact equilibrium at positive radius.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="third-order-dark.png">
  <img src="third-order.png" alt="Top and side views of the threefold magnetic axis beside a third-order flux surface shaded purple to yellow by field strength.">
</picture>

**(a)** The three markers on the magnetic axis are equally spaced in arclength. **(b)** The third-order approximation to the flux surface at $r=0.10$, colored by $|\mathbf B|/B_0$.

## Run the verification

From this directory, with Python 3.12 and pip, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

The computation runs offline after installation. A test run with Python 3.12 took about 10 seconds. A successful run prints the following five checks, with the enclosures for $A$ and $\nu$ after the first one.

```text
PASS  Closure and local uniqueness
PASS  Embedded axis and normal winding N = -3
PASS  Force balance in Boozer coordinates
PASS  Quasisymmetric field strength through degree three
PASS  Covariant components and coordinate Jacobian
```

An inconclusive interval bound or a nonzero symbolic residual stops the program with a nonzero exit status. Run `python axis.py` to check just the geometry.

## 1. Certifying the axis

[axis.py](axis.py) uses real ball arithmetic from python-flint. In terms of arclength $\ell$, the curvature and torsion are

$$
\kappa^2 = A + \sqrt{A^2-1}\cos(2\nu\ell), \qquad \tau = -\nu/\kappa^2.
$$

To find the closing parameters we work in a parallel normal frame $(E_1,E_2)$ with $t=\nu\ell$ and $X=\nu(\Gamma(\ell)-\Gamma(0))$. The tangent is $T=X'$, where primes in this section denote derivatives in $t$. We integrate

$$
T'=a\cos t\,E_1-b\sin t\,E_2, \qquad
E_1'=-a\cos t\,T, \qquad E_2'=b\sin t\,T
$$

from $(T,E_1,E_2)=(e_3,e_1,e_2)$. In physical arclength the curvature vector has components $\nu(a\cos t,-b\sin t)$ in the parallel frame. Its norm gives the curvature and its angular velocity in $\ell$ gives the torsion, with
$A=(a/b+b/a)/2$ and $\nu=1/\sqrt{ab}$.

### Closing equations

Set $t_* = \pi/2$ and $d=E_2(t_*)$. The principal normals at the two endpoints are $e_1$ and $-d$. We solve

$$
X(t_*)\cdot(e_1\times d)=0, \qquad e_1\cdot d=1/2.
$$

The normal lines then intersect at an acute angle of $\pi/3$. Curvature and torsion are even about both endpoints, so half-turns about these lines reverse the curve. Their composition rotates the curve by $2\pi/3$ and advances $t$ by $\pi$. Three applications close the axis with length $L=3\pi/\nu$.

Newton iteration starts at $(a,b)=(2.3307,0.6353)$. It gives a candidate corresponding to

$$
A\approx 1.9707331745488725, \qquad \nu\approx 0.8218172003859264.
$$

To certify the root, let $f$ be the two residuals, $c$ the candidate and $Y$ a fixed invertible approximation to $Df(c)^{-1}$. On the square $C$ of radius $r\approx 10^{-35}$ about $c$, the code bounds every row sum $q_i$ of absolute entries of $\mathrm{Id}-Y Df(C)$ and checks

$$
q_i < 1, \qquad |(Y f(c))_i| + r q_i < r.
$$

Thus $z\mapsto z-Yf(z)$ maps the square strictly into itself and is a contraction. This proves existence and uniqueness within the square.

### Integration error

The code integrates the frame and its parameter derivatives together using Taylor series. On a complex disk of radius $1/2$ about a real step center, sine and cosine have modulus at most $e^{1/2}$. Since $0<b<1$ and $b<a<3$, the maximum absolute row sum of the augmented system matrix is at most $5e^{1/2}<12$. For initial entries bounded by $M$, integration along each radius bounds the solution by $M e^6$. Cauchy's estimate then bounds the tail after degree $n$ at step size $\delta$ by

$$
M e^6 \frac{(2\delta)^{n+1}}{1-2\delta}.
$$

Each step adds this error to every component. Closure uses 16 steps of degree 100. The geometric checks use 128 steps of degree 40 over the same arc.

### Embeddedness and helicity

Let $O$ be the intersection of the normal lines, $z=(e_1\times d)/\sin(\pi/3)$ and $R=X-O$. On the first sixth of the curve, the code verifies $R\cdot e_1<0$ and $z\cdot(R\times T)>0$. The projection onto the plane perpendicular to $z$ stays in a half-plane and its azimuth increases by $\pi/3$. By symmetry the whole projection winds once, monotonically. This proves embeddedness.

The direction $z\times T$ gives a zero-linking reference since a sufficiently small offset projects to a disjoint curve. Relative to this direction, the angle of the Frenet normal is the argument of

$$
z\cdot(T\times T') + i\,z\cdot T'.
$$

The endpoint values are real. The real part is positive on the first quarter of the arc, the imaginary part is negative on the middle half, and the real part is negative on the last quarter. The angle therefore changes by $-\pi$. The half-turns conjugate this expression and reverse traversal, so all six arcs contribute equally. At $\alpha=0$ the first-order displacement has positive normal component and hence the same winding. With the zero-linking longitude this gives $N=-3$.

All sign checks cover whole intervals. The code uses derivative bounds to extend the inequalities from each left endpoint to the next.

## 2. Checking the Taylor coefficients

[verify.py](verify.py) uses exact SymPy arithmetic for arbitrary $A>1$ and $\nu>0$. It works in units $B_0=\bar\eta=\mu_0=1$, with $2\psi=r^2$ and $2\pi\psi$ the toroidal flux. Define

$$
g=L/(2\pi), \quad \ell=g\varphi, \quad \alpha=\vartheta-N\varphi,
\quad u=r\cos\alpha, \quad v=r\sin\alpha.
$$

For the closed example, $N=-3$ and $\iota=-3/2+3r^2/8+O(r^4)$, so $\omega(0)=\nu$ with $\omega$ defined below.

The function `displacements()` gives the homogeneous terms of the position in the Frenet frame. The scalar profiles are in `verify_expansion()`. The code groups terms by total degree in $u,v$ and reduces powers of $m=\kappa\kappa'/\nu$ using $m^2=2A\kappa^2-\kappa^4-1$. Here the prime denotes an arclength derivative.

Write $B$ for the prescribed field strength. The quantities used in the checks are

$$
\omega=(\iota-N)/g, \quad W=(\partial_\ell+\omega\partial_\alpha)\mathbf x,
\quad \widehat G=(G+NI)/g, \quad F=\widehat G+\omega I, \quad S=F/B^2.
$$

The field is $\mathbf B=W/S$. The code recovers the speed $s=\lVert W\rVert$ from the geometry and verifies $Bs=F$. Hence $\mathbf B=B W/s$ as in the paper. Through degree three the strength depends only on $r$ and $\alpha$. The code checks the following identities, with $K$ the coefficient of $d\psi$ in $\mathbf B\cdot d\mathbf x$. We use the solution for $K$ with zero angular mean and no $\ell$ dependence at fixed $\alpha$.

| Identity | Degrees checked |
| --- | --- |
| $\omega\partial_\alpha K=\partial_\psi\widehat G+\omega\partial_\psi I+S\partial_\psi p$ | 0–3 |
| $W\cdot W=s^2$ and $Bs=F$ | 0–3 |
| $W\cdot\mathbf x_\ell=\widehat G S$ | 0–4 |
| $W\cdot\mathbf x_\alpha=IS$ and $W\cdot r\mathbf x_r=r^2KS$ | 1–4 |
| $\det(\mathbf x_u,\mathbf x_v,\mathbf x_\ell)=S$ | 0–3 |

A derivative in $u$ or $v$ lowers the degree by one. For example, checking the cubic Jacobian requires a quartic term in the position. The code constructs that term, setting the free $u^4$ coefficient of the binormal displacement to zero. It also chooses zero quartic coefficients for the pressure and field strength. These auxiliary choices suffice for the third-order check. Fourth-order compatibility would require further equations.
