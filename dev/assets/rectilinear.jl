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
dI(r, w, h) = [4r * h + 2, -2w, 2r^2]   # derivative of I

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

const options = (alg=Vern9(), abstol=1e-13, reltol=1e-13)
f_plus = Flow(ocp, (x, p, τf) -> 1; label="u = +1", options...)
f_minus = Flow(ocp, (x, p, τf) -> -1; label="u = -1", options...)
flow(u) = u > 0 ? f_plus : f_minus

H = pseudo_hamiltonian(ocp)     # H(x, p, u, τf)
ψ(x, p) = dot(p, F1(x...))      # switching function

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
    s[1] = dot(p0, dI(x0...))       # choice of the costate
    s[2] = dot(p0, F0(x0...))       # transversality at 0
    s[3] = H(x0, p0, -1, τ[end])    # free final time
    s[4:end-2] = ψs                 # switchings
    s[end-1] = x[3] - hf            # target
    s[end] = dot(p, F0(x...))       # transversality at τf
    return nothing
end

function guess(E0, τ)
    x0 = orbit(E0, h0)
    p0 = [F0(x0...)'; F1(x0...)'; dI(x0...)'] \ [0, -x0[1], 0]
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
