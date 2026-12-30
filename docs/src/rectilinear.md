# [Rectilinear orbits](@id rectilinear)

A spacecraft moves on a half-line, attracted by a fixed centre and controlled by a bounded thrust. It has to change its energy in minimum time, and its trajectories go through collisions with the centre. This page computes, by indirect shooting with [OptimalControl.jl](https://control-toolbox.org/OptimalControl.jl) [^1], two extremals of this problem that join the same two levels of energy, one of which goes through one more collision, hence makes an extra turn between its first and its last collisions. Both are strict local minimisers with respect to their switching times, although one of them is about 45% slower than the other.

The example comes from [^2], where the proofs of the general statements quoted below can be found. The page can be read without the paper. Its code is complete, and can be [downloaded as a single script](@ref rectilinear-code).

## The problem and its regularisation

In suitable units, the distance ``r`` to the centre obeys the controlled Kepler equation
```math
\ddot r = -\frac{1}{r^2} + u, \qquad |u| \leq 1.
```
This is the limit of the planar and spatial problems when the angular momentum vanishes, that is, when the eccentricity tends to one. The solutions reach ``r = 0`` in finite time with an infinite velocity, whereas the energy
```math
h := \frac{1}{2}\dot r^2 - \frac{1}{r}
```
has a finite limit at such a collision. This allows us to continue the motion through collisions, by means of a change of time that goes back to Levi-Civita [^3] and Sundman, used here for all energies at once as in [^4]. Let ``\tau`` be the new time, defined by ``\mathrm{d}t = r\,\mathrm{d}\tau``, denote by a prime the derivative with respect to ``\tau``, and let ``w := r' = r\dot r``. The state ``x := (r,w,h)`` obeys the control-affine system
```math
x' = F_0(x) + u\,F_1(x), \qquad
F_0(x) := \begin{pmatrix} w \\ 1 + 2hr \\ 0 \end{pmatrix}, \qquad
F_1(x) := \begin{pmatrix} 0 \\ r^2 \\ w \end{pmatrix},
```
which is smooth, also at ``r = 0``. The three coordinates are not independent: the definition of ``h``, multiplied by ``2r^2``, reads
```math
I(x) = 0, \qquad I(x) := 2r^2h - w^2 + 2r,
```
and ``I`` is a first integral of the system for every control. The state space is thus a surface ``N``, the component of ``\{I = 0\}`` where ``r \geq 0``. A collision is an ordinary point of ``N``, of the form ``(0,0,h)``. There, ``w' = 1``: trajectories cross the *collision line* ``\{r = w = 0\}`` transversally.

Where the energy is negative, the points of ``N`` are
```math
r = \frac{1 - \cos E}{2|h|}, \qquad w = \frac{\sin E}{\sqrt{2|h|}},
```
where the angle ``E`` is the *eccentric anomaly*. This part of ``N`` is a cylinder: every level of ``h`` is a circle, which is a Keplerian orbit, and the angle ``E`` measures the turns around the cylinder. Collisions correspond to ``E = 0``, and *apocentres*, where ``r = 1/|h|`` is the largest on the orbit, to ``E = \pi``, modulo ``2\pi``.

We look for the fastest transfer from the level ``h_0 = -3.5`` to the level ``h_f = -2.4``. The position on each of the two orbits is free, and the physical time becomes an integral cost:
```math
\begin{cases}
  t_f = \displaystyle\int_0^{\tau_f} r(\tau)\,\mathrm{d}\tau \to \min, \\
  x'(\tau) = F_0(x(\tau)) + u(\tau)\,F_1(x(\tau)), \quad |u(\tau)| \leq 1, \quad \tau \in [0,\tau_f], \\
  I(x(0)) = 0, \quad h(0) = h_0, \quad h(\tau_f) = h_f,
\end{cases}
```
where the final time ``\tau_f`` is free. The constraint ``I = 0`` is imposed at the initial time only, since it is preserved by the dynamics. A solution satisfies ``h_0 \leq h \leq h_f`` along the whole transfer. Indeed, the piece of a trajectory between the last passage at ``h_0`` before the first passage at ``h_f``, and this first passage, is itself a transfer, and it is faster if anything has been removed.

```@example rectilinear
using OptimalControl        # definition of the problem, flows
using OrdinaryDiffEqVerner  # integrator of the flows
using MINPACK               # solver of the shooting equations
using CairoMakie            # figure
using LinearAlgebra: dot, norm, nullspace, eigvals, Symmetric
using Printf

const h0, hf = -3.5, -2.4

# Functions of the coordinates, called as F0(x...) on a point x = (r, w, h)
F0(r, w, h) = [w, 1 + 2h * r, 0]
F1(r, w, h) = [0, r^2, w]
I(r, w, h) = 2r^2 * h - w^2 + 2r
∇I(r, w, h) = [4r * h + 2, -2w, 2r^2]   # gradient of I

# Point of the level h with eccentric anomaly E
orbit(E, h) = [(1 - cos(E)) / (2abs(h)), sin(E) / sqrt(2abs(h)), h]

ocp = @def begin
    τf ∈ R, variable
    τ ∈ [0, τf], time
    x = (r, w, h) ∈ R³, state
    u ∈ R, control
    -1 ≤ u(τ) ≤ 1
    I(x(0)...) == 0
    h(0) == h0
    h(τf) == hf
    ẋ(τ) == F0(x(τ)...) + u(τ) * F1(x(τ)...)
    ∫(r(τ)) → min
end
nothing # hide
```

## Extremals

The Pontrjagin maximum principle introduces a costate ``p = (p_r,p_w,p_h)``, a row vector, and the Hamiltonian
```math
H(x,p,u) := p\,F_0(x) + u\,p\,F_1(x) - r.
```
The coefficient ``-1`` of the cost ``r`` means that the extremal is *normal*. For this problem, the abnormal extremals, for which this coefficient is zero, are never optimal [^2]. The conditions are the following.

The control maximises ``H``, so that ``u = \operatorname{sgn}\psi`` where the *switching function* ``\psi := p\,F_1(x) = p_w r^2 + p_h w`` does not vanish. Since the final time is free, ``H = 0`` along the extremal. Since the positions on the two orbits are free, the costate vanishes on the directions tangent to these orbits, which are spanned by ``F_0``; hence the transversality conditions ``p\,F_0(x) = 0`` at both ends. Finally, the state belongs to the surface ``N``, and only the restriction of ``p`` to the tangent plane of ``N`` matters: ``p`` is defined up to the addition of a multiple of ``I'(x)``. We fix this freedom by imposing ``p(0)\,\nabla I(x(0)) = 0``, where the gradient ``\nabla I`` is a column vector.

*Switchings at collisions.* At a collision ``F_1 = 0``, so that ``\psi = 0`` for every costate. Moreover ``H = p_w`` there, hence ``p_w = 0``, and the derivative of the switching function is
```math
\psi' = -r^2 p_r + (1 + 2hr)\,p_h = p_h.
```
If ``p_h \neq 0``, the control therefore switches at the collision. In addition, there is at most one switching between two consecutive collisions [^2], so that an extremal is a finite sequence of arcs with ``u = \pm 1``.

*No switching at apocentres.* At an apocentre ``w = 0`` and ``r > 0``. If ``\psi = p_w r^2`` were zero, then ``p_w = 0``, and ``H = 0`` would reduce to ``r = 0``, which is impossible. Since ``h' = uw``, the greedy strategy to increase the energy, ``u = \operatorname{sgn} w``, switches at apocentres: a normal extremal that goes through an apocentre thus never follows it.

One flow is defined for each of the two values of the control. The time ``\tau_f`` is the variable of the problem, and is passed to the flows by keyword.

```@example rectilinear
const options = (alg=Vern9(), abstol=1e-13, reltol=1e-13)
f_plus = Flow(ocp, (x, p, τf) -> 1; label="u = +1", options...)
f_minus = Flow(ocp, (x, p, τf) -> -1; label="u = -1", options...)
flow(u) = u > 0 ? f_plus : f_minus

H = pseudo_hamiltonian(ocp)     # H(x, p, u, τf)
ψ(x, p) = dot(p, F1(x...))      # switching function
nothing # hide
```

## Shooting

We look for extremals that start with ``u = -1`` and have ``m`` switchings, at the times ``\tau_1 < \dots < \tau_m``. The unknowns are the initial anomaly ``E_0``, which gives the initial point ``x_0``, the initial costate ``p_0``, the switching times and the final time:
```math
\xi := (E_0, p_0, \tau_1, \dots, \tau_m, \tau_f).
```
There are ``m + 5`` of them, and as many equations:
```math
p_0\,\nabla I(x_0) = 0, \quad p_0\,F_0(x_0) = 0, \quad H(x_0,p_0,-1) = 0, \quad
\psi(\tau_i) = 0 \ \ (i = 1, \dots, m), \quad h(\tau_f) = h_f, \quad (p\,F_0(x))(\tau_f) = 0.
```
The switchings at collisions need no special treatment: ``\psi`` vanishes there with a derivative ``p_h`` that is not zero, so that the equation ``\psi(\tau_i) = 0`` also determines them.

```@example rectilinear
# Arcs with controls u1, -u1, u1..., switching at τ[1:end-1], with final time τ[end].
# Returns the final point and the values of ψ at the switching times.
function bang(x0, p0, u1, τ)
    x, p, u, τ0 = x0, p0, u1, 0
    s = eltype(p0)[]
    for (i, τi) in enumerate(τ)
        x, p = flow(u)(τ0, x, p, τi; variable=τ[end], unsafe=true)
        i < length(τ) && push!(s, ψ(x, p))
        u, τ0 = -u, τi
    end
    return x, p, s
end

function shoot!(s, ξ)
    x0, p0, τ = orbit(ξ[1], h0), ξ[2:4], ξ[5:end]
    x, p, ψs = bang(x0, p0, -1, τ)
    s[1] = dot(p0, ∇I(x0...))       # choice of the costate
    s[2] = dot(p0, F0(x0...))       # transversality at 0
    s[3] = H(x0, p0, -1, τ[end])    # free final time
    s[4:end-2] = ψs                 # switchings
    s[end-1] = x[3] - hf            # target
    s[end] = dot(p, F0(x...))       # transversality at τf
    return nothing
end
nothing # hide
```

The initial guesses are rounded values of solutions computed beforehand, with ``m = 3`` and ``m = 5``. They only contain ``E_0`` and the times, since the first three equations are linear in ``p_0`` and determine it from ``E_0``. The equations are then solved by the hybrid Powell method of MINPACK.

```@example rectilinear
function guess(E0, τ)
    x0 = orbit(E0, h0)
    p0 = [F0(x0...)'; F1(x0...)'; ∇I(x0...)'] \ [0, -x0[1], 0]
    return [E0; p0; τ]
end

function shoot(ξ)
    sol = fsolve(shoot!, ξ; tol=1e-12)
    s = similar(sol.x)
    shoot!(s, sol.x)
    norm(s) < 1e-10 || error("shooting did not converge: $sol")
    @printf("%d switchings: E0 = %.6f, τf = %.6f, norm of the residual %.1e\n",
        length(ξ) - 5, sol.x[1], sol.x[end], norm(s))
    return sol.x
end

ξ1 = shoot(guess(4.444, [0.69, 1.94, 3.25, 4.08]))
ξ2 = shoot(guess(6.2682, [0.0056, 0.63, 2.34, 3.49, 4.93, 5.47]))
nothing # hide
```

## Checking the maximum principle

A zero of the shooting function is an extremal only if the sign of ``\psi`` agrees with the control on every arc. This is checked on a grid of each arc, together with ``I = 0``, ``H = 0`` and the inequalities ``h_0 < h < h_f`` inside the transfer. The number of turns is the variation of ``E`` divided by ``2\pi``.

```@example rectilinear
function check(name, ξ; n=400)
    x, p, τ = orbit(ξ[1], h0), ξ[2:4], ξ[5:end]
    u, a = -1, 0.0
    tf, turns, margin, drift, hmin, hmax = 0.0, 0.0, Inf, 0.0, Inf, -Inf
    points, curve = Vector{Float64}[], [Point3f(x)]
    anomaly(x) = atan(sqrt(2abs(x[3])) * x[2], 1 + 2x[3] * x[1])
    E = anomaly(x)
    for (i, b) in enumerate(τ)
        tf += objective(flow(u)((a, b), x, p; variable=τ[end]))     # ∫ r dτ on the arc
        for (j, t) in enumerate(range(a, b; length=n + 1)[2:end])
            y, q = flow(u)(a, x, p, t; variable=τ[end])
            turns += rem2pi(anomaly(y) - E, RoundNearest) / 2π
            E = anomaly(y)
            j < n && (margin = min(margin, u * ψ(y, q)))    # ψ = 0 at the ends of the arc
            drift = max(drift, abs(I(y...)), abs(H(y, q, u, τ[end])))
            i + j > 2 && (hmin = min(hmin, y[3]))               # without the initial point
            i + j < length(τ) + n && (hmax = max(hmax, y[3]))   # without the final point
            push!(curve, Point3f(y))
        end
        x, p = flow(u)(a, x, p, b; variable=τ[end])
        i < length(τ) && push!(points, x)
        u, a = -u, b
    end
    println(name)
    @printf("  tf = %.6f, %d switchings, %.2f turns\n", tf, length(points), turns)
    for (i, (r, _, h)) in enumerate(points)
        @printf("    τ%d = %.6f   r = %.6f   h = %.6f%s\n", i, τ[i], abs(r), h,
            abs(r) < 1e-10 ? "   (collision)" : "")
    end
    @printf("  min of u ψ inside the arcs: %.1e\n", margin)
    @printf("  max of |I| and |H|: %.1e\n", drift)
    @printf("  min of h - h0 and of hf - h inside: %.1e, %.1e\n", hmin - h0, hf - hmax)
    margin > 0 || error("the maximum principle does not hold")
    h0 < hmin && hmax < hf || error("the extremal leaves the levels between h0 and hf")
    return tf, curve, Point3f.(points)
end

tf1, curve1, points1 = check("First extremal", ξ1)
tf2, curve2, points2 = check("Second extremal", ξ2)
@printf("Ratio of the final times: %.3f\n", tf2 / tf1)
```

The maximum principle holds in both cases. The smallest value of ``u\psi`` is much smaller for the second extremal because of its first arc, which is very short and close to a collision: there ``|\psi|`` starts from ``r(0) \simeq 1.6 \cdot 10^{-5}``, by the conditions ``H = 0`` and ``p\,F_0 = 0`` at the initial time.

## The two extremals

```@example rectilinear
function draw(file)
    blue, orange, grey = "#0072B2", "#E69F00", (:black, 0.12)
    hmin, hmax = -3.65, -2.25
    circle(h) = [Point3f(orbit(E, h)) for E in range(0, 2π; length=200)]
    fig = Figure(; size=(520, 507), fontsize=15, figure_padding=(0, 13, 0, 0))
    ax = Axis3(fig[1, 1]; azimuth=-0.2π, elevation=0.13π, aspect=(1, 1, 1.25),
        xlabel=L"r", ylabel=L"w", zlabel=L"h", xlabelsize=20, ylabelsize=20, zlabelsize=20,
        xticks=0:0.2:0.4, yticks=-0.4:0.4:0.4, zticks=[-3.5, -3, -2.4],
        xgridvisible=false, ygridvisible=false, zgridvisible=false, protrusions=(26, 52, 52, 0))
    # the cylinder, the levels h0 and hf (dashed) and the collision line
    for E in range(0, 2π; length=25)[2:end-1]
        lines!(ax, [Point3f(orbit(E, h)) for h in range(hmin, hmax; length=50)]; color=grey, linewidth=0.9)
    end
    for h in range(hmin, hmax; length=11)
        lines!(ax, circle(h); color=grey, linewidth=0.9)
    end
    for h in (h0, hf)
        lines!(ax, circle(h); color=:black, linewidth=1.3, linestyle=:dash)
    end
    lines!(ax, [Point3f(0, 0, hmin), Point3f(0, 0, hmax)]; color=:black, linewidth=1.6)
    # the extremals, with their switchings (dots) and endpoints (squares)
    for (curve, points, color, linewidth, linestyle, size) in (
        (curve2, points2, orange, 4.5, :dash, 14), (curve1, points1, blue, 2.3, :solid, 9))
        lines!(ax, curve; color, linewidth, linestyle)
        scatter!(ax, points; color, markersize=size)
        scatter!(ax, curve[[1, end]]; color, markersize=size + 1, marker=:rect)
    end
    save(file, fig)
    return nothing
end

draw("extra-turn.svg")
```

![Two extremals on the cylinder, from the lower to the upper level of energy](extra-turn.svg)

*Two normal extremals from ``h_0 = -3.5`` to ``h_f = -2.4``, drawn on the cylinder of negative energies, in the coordinates ``(r,w,h)``. The vertical line is the collision line, and the dashed circles are the levels ``h_0`` and ``h_f``. Dots mark the switchings, and squares the endpoints. Blue solid line: three switchings, two of them at collisions, ``t_f \simeq 0.552``. Orange dashed line: five switchings, three of them at collisions, ``t_f \simeq 0.802``; its initial point and its first switching almost coincide.*

Both extremals start with ``u = -1`` while the spacecraft falls towards the centre (``w < 0``), and switch at every collision and once before each apocentre. The second one starts just before a collision, and goes through the collision line three times instead of two: between its first and its last collisions, it makes two turns around the cylinder, and the first extremal only one. The total variations of ``E`` printed above, 2.19 and 1.58 turns, differ by less than one turn because the positions on the initial and final orbits are not the same.

Even along the first extremal, the energy is not monotone. It increases as long as ``u`` and ``w`` have the same sign. As a normal extremal cannot switch at an apocentre, the control changes sign slightly before, and the energy decreases until the apocentre is reached.

## Local optimality

The second extremal is slower than the first one, and is not a global minimiser. It is nevertheless a strict local minimiser in the following sense. Fix the number ``m`` of switchings and the first control ``u = -1``; the transfer then depends on ``z := (E_0, \tau_1, \dots, \tau_m, \tau_f)`` only, and we minimise ``t_f`` under the constraint ``h(\tau_f) = h_f``, a problem in finite dimension. See [^5] and [^6] for the connection between such problems and second-order conditions for bang-bang controls. Let
```math
L := t_f - \lambda\,(h(\tau_f) - h_f)
```
be its Lagrangian, a function of ``z``. If ``L'(z) = 0`` for some real ``\lambda``, and if the Hessian of ``L`` is positive definite on the tangent space of the constraint, then ``z`` is a strict local minimiser.

The function below returns the eigenvalues of this restricted Hessian and the norm of ``L'(z)``. The derivatives are central differences in high precision, with a step far below the errors of the integration scheme (Runge-Kutta of order 4), so that they are those of the discretised arcs.

```@example rectilinear
function second_order(z; n=100)
    function endpoint(z)            # (tf, h(τf))
        r, w, h = orbit(z[1], h0)
        y, u, a = [r, w, big(h), big(0)], -1, big(0)
        g(y) = [y[2], 1 + 2y[3] * y[1] + u * y[1]^2, u * y[2], y[1]]
        for b in z[2:end]
            d = (b - a) / n
            for _ in 1:n
                k1 = g(y); k2 = g(y + d / 2 * k1); k3 = g(y + d / 2 * k2); k4 = g(y + d * k3)
                y += d / 6 * (k1 + 2k2 + 2k3 + k4)
            end
            a, u = b, -u
        end
        return y[4], y[3]
    end
    z, k, ε = big.(z), length(z), big"1e-18"
    e(i) = [i == j ? ε : zero(ε) for j in 1:k]
    f0, fp, fm = endpoint(z), [endpoint(z + e(i)) for i in 1:k], [endpoint(z - e(i)) for i in 1:k]
    dt, dh = [[(fp[i][c] - fm[i][c]) / 2ε for i in 1:k] for c in 1:2]
    λ = dot(dt, dh) / dot(dh, dh)
    L(f) = f[1] - λ * f[2]
    M = [Float64(i == j ? (L(fp[i]) - 2L(f0) + L(fm[i])) / ε^2 :
                 (L(endpoint(z + e(i) + e(j))) - L(fp[i]) - L(fp[j]) + L(f0)) / ε^2) for i in 1:k, j in 1:k]
    Z = nullspace(Float64.(dh)')    # tangent space of the constraint
    return eigvals(Symmetric(Z' * M * Z)), Float64(norm(dt - λ * dh))
end

for (name, ξ) in (("First extremal", ξ1), ("Second extremal", ξ2))
    vals, residual = second_order([ξ[1]; ξ[5:end]])
    @printf("%s: norm of L' %.1e, smallest eigenvalue %.2e\n", name, residual, vals[1])
    vals[1] > 0 || error("not a strict local minimiser")
end
```

All the eigenvalues are positive: both extremals are strict local minimisers with respect to the initial position and the switching times. This does not prove that the first one is optimal among all transfers.

## [Reproducibility of the example](@id rectilinear-code)

The results and the figure above are computed by the code of this page when the documentation is built. No random number is used, and all the options that differ from the default ones appear in the code.

| Download | Contents |
| :--- | :--- |
| [`rectilinear.jl`](assets/rectilinear.jl) | the code of this page, as a single script |
| [`Project.toml`](assets/Project.toml) | the packages this documentation depends on directly |
| [`Manifest.toml`](assets/Manifest.toml) | the exact version of every package in the resolved dependency tree |

With the three files in the same folder, and the version of Julia given below, the following commands print the values and write the figure in `extra-turn.svg`:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. rectilinear.jl
```

::: details Environment used to build this page

```@example environment
using InteractiveUtils # hide
versioninfo() # hide
```

```@example environment
using Pkg # hide
Pkg.status() # hide
```

:::

## References

[^1]: Caillau, J.-B.; Cots, O.; Gergaud, J.; Martinon, P.; Sed, S. OptimalControl.jl: a Julia package to model and solve optimal control problems with ODEs. *J. Open Source Softw.* **11** (2026), no. 126, 10630. [doi:10.21105/joss.10630](https://doi.org/10.21105/joss.10630)

[^2]: Daluiso, R.; Caillau, J.-B. Control of regularised rectilinear Keplerian orbits. Preprint (2026), [hal-05920883](https://hal.science/hal-05920883).

[^3]: Levi-Civita, T. Sur la régularisation du problème des trois corps. *Acta Math.* **42** (1920), 99-144. [doi:10.1007/BF02404404](https://doi.org/10.1007/BF02404404)

[^4]: Ortega, R. Linear motions in a periodically forced Kepler problem. *Port. Math.* **68** (2011), no. 2, 149-176. [doi:10.4171/PM/1885](https://doi.org/10.4171/PM/1885)

[^5]: Agrachev, A. A.; Stefani, G.; Zezza, P. Strong optimality for a bang-bang trajectory. *SIAM J. Control Optim.* **41** (2002), no. 4, 991-1014. [doi:10.1137/S036301290138866X](https://doi.org/10.1137/S036301290138866X)

[^6]: Maurer, H.; Osmolovskii, N. P. Second order sufficient conditions for time-optimal bang-bang control. *SIAM J. Control Optim.* **42** (2004), no. 6, 2239-2263. [doi:10.1137/S0363012902402578](https://doi.org/10.1137/S0363012902402578)
