# The semi-analytic first- and second-order expansions of the belief dynamics
# (the tensor-contraction kernels) against central finite differences of the
# belief map, at knot points with random controls and feedback gains.
#
# With THIRD_ORDER_EXPANSION[] = false the covariance expansions use the first
# and second derivatives of the nominal map but not its third, so they are
# exact only when the discrete nominal map has no third derivatives. The
# light-dark problem (linear dynamics, quadratic observation noise) satisfies
# this; the nonlinear models below check the third-order completion.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using Test, LinearAlgebra, StaticArrays, Random

isdefined(Main, :_feature_problem) || include(joinpath(@__DIR__, "feature_matrix_test.jl"))

function _expansion_point(; seed=1, kwargs...)
    prob = _feature_problem(; constrained=false, kwargs...)
    solver = PO.DDPSolver(prob; options=PO.DDPSolverOptions(dynamics_expansion_order=2, verbose=0,
        show_summary=false))
    Z = solver.common.Z
    rng = Xoshiro(seed)
    for k in 1:length(Z)-1
        u = PO.control(Z[k])
        u .= 0.3 .* randn(rng, length(u))
    end
    PO.rollout!(PO.StaticReturn(), solver.model, Z, PO.state(Z[1]))
    return solver, rng
end

# Random direction scaled to the size of each component; its covariance blocks
# are symmetric because the expansions are projected onto symmetric
# covariance perturbations.
function _belief_direction(rng, n, m)
    d = randn(rng, n + 2n^2 + m + m * n)
    for block in (n+1:n+n^2, n+n^2+1:n+2n^2)
        M = reshape(view(d, block), n, n)
        M .= 1e-2 .* (M + M') ./ 2
    end
    return d
end

function _perturbed(z, v)
    zp = deepcopy(z)
    nx = length(PO.state(z))
    PO.setstate!(zp, PO.state(z) + v[1:nx])
    PO.setcontrol!(zp, PO.control(z) + v[nx+1:end])
    return zp
end

@testset "belief expansions match finite differences" begin
    cases = [
        ("light-dark, continuous", (;)),
        ("light-dark, impulsive", (; maneuvertype=PO.IMPULSIVE)),
        # The chain rule over observation substeps
        ("light-dark, three observation substeps", (; observation_times=[1/3, 2/3, 1.0])),
    ]
    @testset "$name" for (name, kwargs) in cases
        solver, rng = _expansion_point(; kwargs...)
        n, m = 4, 2
        nx, nu = n + 2n^2, m + m * n
        X, U = 1:nx, nx+1:nx+nu
        for k in (1, 4, 7)
            model, z = solver.model[k], solver.common.Z[k]
            D = solver.common.D[k]
            J, H = similar(D.jac_f), similar(D.hess_f)
            PO.jacobian_and_derivative!(model, H, J, similar(D.f), z)
            f(v) = Vector(PO.discrete_dynamics(model, _perturbed(z, v)))
            function J_at(v)
                Jv, Hv = similar(J), similar(H)
                PO.jacobian_and_derivative!(model, Hv, Jv, similar(D.f), _perturbed(z, v))
                return Jv[1:nx, :]
            end
            d1, d2 = _belief_direction(rng, n, m), _belief_direction(rng, n, m)

            # First order: J d1
            h = 1e-6
            fd = (f(h * d1) - f(-h * d1)) / 2h
            @test norm(J[1:nx, :] * d1 - fd) <= 1e-6 * norm(fd)

            # Second order: the state-state and control-control blocks, which
            # the solver contracts in full, and the control-state block, used
            # as fux = H[:, u, x]. Each is checked as d1' H d2 per output.
            h = 1e-5
            for (A, B) in ((X, X), (U, U), (U, X))
                a, b = zeros(nx + nu), zeros(nx + nu)
                a[A] .= d1[A]
                b[B] .= d2[B]
                fd = (J_at(h * b) - J_at(-h * b)) / 2h * a
                Hab = [sum(H[o, i, j] * a[i] * b[j] for i in A, j in B) for o in 1:nx]
                @test norm(Hab - fd) <= 1e-5 * norm(fd)
            end
            for A in (X, U)
                @test H[1:nx, A, A] ≈ permutedims(H[1:nx, A, A], (1, 3, 2)) rtol=1e-12
            end
        end
    end
end

# Nonlinear models that leave every derivative the expansion uses nonzero:
# dynamics with state-control and control-control curvature (so the
# gain-control block is nonzero), observations with second and third
# derivatives, and process noise depending on both state and control.
PO.@autodiff struct CurvedDynamics <: PO.AbstractContinuousDynamics end
PO.dynamics(::CurvedDynamics, x, u, t) = @SVector [x[3], x[4], u[1] + 0.2 * x[1] * u[2] + 0.1 * u[1] * u[2],
    u[2] - 0.1 * sin(x[2]) + 0.05 * x[3]^2]
PO.state_dim(::CurvedDynamics) = 4
PO.control_dim(::CurvedDynamics) = 2
# The impulse enters the velocities; the dynamics then see the zeroed input.
PO.impulsive_dynamics(::CurvedDynamics, x, u, t) = @SVector [x[1], x[2], x[3] + u[1], x[4] + u[2]]
function PO.impulsive_dynamics!(model::CurvedDynamics, xi, x, u, t)
    xi .= PO.impulsive_dynamics(model, x, u, t)
    return nothing
end

PO.@autodiff struct CurvedObservation <: PO.AbstractObservation end
PO.evaluate(::CurvedObservation, x, t) =
    @SVector [sqrt((x[1] - 5)^2 + (x[2] - 5)^2), x[1] * x[2] + sin(x[1])]
function PO.evaluate!(model::CurvedObservation, y, x, t)
    y .= PO.evaluate(model, x, t)
    return nothing
end
PO.state_dim(::CurvedObservation) = 4
PO.output_dim(::CurvedObservation) = 2

# Quadratic observation: second derivatives only, so the second-order closure is
# exact together with linear dynamics.
PO.@autodiff struct QuadraticObservation <: PO.AbstractObservation end
PO.evaluate(::QuadraticObservation, x, t) = @SVector [0.5 * x[1]^2 + x[2], x[1] * x[2]]
function PO.evaluate!(model::QuadraticObservation, y, x, t)
    y .= PO.evaluate(model, x, t)
    return nothing
end
PO.state_dim(::QuadraticObservation) = 4
PO.output_dim(::QuadraticObservation) = 2

PO.@autodiff struct CurvedNoise <: PO.AbstractProcessNoise end
PO.evaluate(::CurvedNoise, x, u) = @SMatrix [1e-2*(1 + 0.3x[1]*u[1]) 0 0 0;
                                             0 1e-2*(1 + 0.2x[2]^2) 0 0;
                                             0 0 1e-2*(1 + 0.4u[2]^2 + 0.1x[1]*x[3]) 0;
                                             0 0 0 1e-2*(1 + 0.2u[1]*u[2])]
function PO.evaluate!(model::CurvedNoise, F, x, u)
    F .= PO.evaluate(model, x, u)
    return nothing
end
PO.state_dim(::CurvedNoise) = 4
PO.control_dim(::CurvedNoise) = 2
PO.output_dim(::CurvedNoise) = 4

# Worst relative error of J d1 and of d1' H d2 on the blocks the solver uses,
# against central differences of the map and of the exact Jacobian.
function _expansion_errors(; kwargs...)
    solver, rng = _expansion_point(; kwargs...)
    n, m = 4, 2
    nx, nu = n + 2n^2, m + m * n
    X, U = 1:nx, nx+1:nx+nu
    worst_J, worst_H = 0.0, 0.0
    for k in (1, 4, 7)
        model, z = solver.model[k], solver.common.Z[k]
        D = solver.common.D[k]
        J, H = similar(D.jac_f), similar(D.hess_f)
        PO.jacobian_and_derivative!(model, H, J, similar(D.f), z)
        f(v) = Vector(PO.discrete_dynamics(model, _perturbed(z, v)))
        function J_at(v)
            Jv = similar(J)
            PO.jacobian!(model, Jv, similar(D.f), _perturbed(z, v))
            return Jv[1:nx, :]
        end
        d1, d2 = _belief_direction(rng, n, m), _belief_direction(rng, n, m)
        fd = (f(1e-6 * d1) - f(-1e-6 * d1)) / 2e-6
        worst_J = max(worst_J, norm(J[1:nx, :] * d1 - fd) / norm(fd))
        h = 1e-5
        for (A, B) in ((X, X), (U, U), (U, X))
            a, b = zeros(nx + nu), zeros(nx + nu)
            a[A] .= d1[A]
            b[B] .= d2[B]
            fd = (J_at(h * b) - J_at(-h * b)) / 2h * a
            Hab = [sum(H[o, i, j] * a[i] * b[j] for i in A, j in B) for o in 1:nx]
            worst_H = max(worst_H, norm(Hab - fd) / norm(fd))
        end
    end
    return worst_J, worst_H
end

@testset "belief expansions with nonlinear models" begin
    previous = PO.THIRD_ORDER_EXPANSION[]
    try
        substeps = (("one observation substep", [1.0]), ("three observation substeps", [1/3, 2/3, 1.0]))
        maneuvers = (("continuous", PO.CONTINUOUS), ("impulsive", PO.IMPULSIVE))
        @testset "second-order closure, $mname, $name" for (mname, maneuvertype) in maneuvers, (name, times) in substeps
            # Exact for linear dynamics and a quadratic observation; nonlinear noise.
            PO.THIRD_ORDER_EXPANSION[] = false
            eJ, eH = _expansion_errors(; observation=QuadraticObservation(), noise=CurvedNoise(),
                observation_times=times, maneuvertype)
            @test eJ <= 1e-6
            @test eH <= 1e-5
        end
        @testset "third-order completion, $mname, $name" for (mname, maneuvertype) in maneuvers, (name, times) in substeps
            models = (; model=CurvedDynamics(), observation=CurvedObservation(), noise=CurvedNoise(),
                observation_times=times, maneuvertype)
            PO.THIRD_ORDER_EXPANSION[] = false
            eJ, eH_closure = _expansion_errors(; models...)
            @test eJ <= 1e-6
            @test eH_closure > 1e-3      # the closure misses the third derivatives
            PO.THIRD_ORDER_EXPANSION[] = true
            _, eH = _expansion_errors(; models...)
            @test eH <= 1e-5
        end
    finally
        PO.THIRD_ORDER_EXPANSION[] = previous
    end
end

# The impulse, and with it the feedback correction, acts once at the start of
# the knot interval: the estimated state propagates with S = f_x + f_u K over
# the first substep and with f_x alone afterwards, where f_u vanishes.
@testset "impulsive feedback acts once" begin
    solver, _ = _expansion_point(; maneuvertype=PO.IMPULSIVE, model=CurvedDynamics(),
        observation_times=[1/3, 2/3, 1.0])
    model, z = solver.model[4], solver.common.Z[4]
    PO.discrete_dynamics(model, z)
    cov = model.model_dyn_cov
    K = reshape(Vector(PO.control(z)[3:end]), 2, 4)
    @test cov.S[1] ≈ cov.Dn[1].fx + cov.Dn[1].fu * K rtol=1e-12
    @test norm(cov.Dn[1].fu * K) > 1e-3
    for k in 2:3
        @test iszero(cov.Dn[k].fu)
        @test cov.S[k] == cov.Dn[k].fx
    end
end
