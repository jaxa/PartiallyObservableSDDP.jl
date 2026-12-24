# Allocation regression tests: after warm-up, the work of every solver
# iteration allocates nothing, and so does a complete augmented Lagrangian
# solve restarted from the initial guess. The quick start problem has belief
# maps with state- and control-dependent noise models, a scheduled
# observation, structured (component) costs and constraints, and both a stage
# and a terminal constraint; the second-order expansions include the third
# derivatives (`PO.THIRD_ORDER_EXPANSION[]`). Measured with one thread only:
# `Threads.@threads` creates tasks, which allocate.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using Test

if !isdefined(Main, :Quickstart)
    let quickstart = Core.eval(Main, :(module Quickstart end))
        redirect_stdout(devnull) do
            Base.include(quickstart, joinpath(@__DIR__, "..", "examples", "quickstart.jl"))
        end
    end
end

module AllocationTest
using Test
import ..PO, ..Quickstart

warm_bytes(f::F) where {F} = (f(); f(); min(@allocated(f()), @allocated(f())))

solver_options() = PO.ALSolverOptions(; verbose=0, show_summary=false)

# Restart `solver` from the initial trajectory with zero gains and duals.
function restart!(solver, initial, radius)
    ddp = PO.get_ddp(solver)
    copyto!(ddp.common.Z, initial)
    copyto!(ddp.common.Z_bar, initial)
    foreach(gain -> fill!(gain, 0), ddp.common.gains)
    PO.reset!(PO.get_constraints(solver))
    solver.opts.trust_region_radius = radius
    return solver
end

# The quick start problem with its dynamics integrated by OrdinaryDiffEq
# (Vern7), as in the Earth-to-Mars and CRTBP examples.
function diffeq_problem()
    q = Quickstart
    return PO.Problem(q.dynamics; epoch=q.epoch,
        initial_state=(nominal=q.x0, error_covariance=q.Σ0, estimated_state_covariance=q.P0),
        process_noise=q.ConstantNoise(1e-4),
        objective=(stage=q.cost, terminal=q.cost),
        constraints=[PO.StochasticControlNorm(5.0; probability=0.99, smoothing=1e-8) => :stages,
                     PO.GoalConstraint(q.xf) => :terminal => (penalty_initial=10.0,)],
        integration=PO.DiffEq(q.dynamics))
end

function solve_checks(prob)
    solver = PO.ALSolver(prob; options=solver_options())
    initial = copy(PO.get_ddp(solver).common.Z)
    radius = solver.opts.trust_region_radius
    PO.solve!(solver)
    first_iterations = PO.iterations(solver)
    PO.solve!(restart!(solver, initial, radius))
    bytes = @allocated PO.solve!(restart!(solver, initial, radius))
    @test bytes == 0
    @test PO.status(solver) == PO.SOLVE_SUCCEEDED
    @test PO.iterations(solver) == first_iterations
    return nothing
end

function allocation_checks()
    prob = Quickstart.prob
    solver = PO.ALSolver(prob; options=solver_options())
    initial = copy(PO.get_ddp(solver).common.Z)
    radius = solver.opts.trust_region_radius
    PO.solve!(solver)
    first_iterations = PO.iterations(solver)

    ddp = PO.get_ddp(solver)
    Z, Z_bar = ddp.common.Z, ddp.common.Z_bar
    conset = PO.get_constraints(solver)
    @testset "iteration kernels" begin
        @test warm_bytes(() -> PO.dynamics_expansion!(ddp, Z)) == 0
        @test warm_bytes(() -> PO.cost_expansion!(ddp.obj, ddp.common.Efull, Z)) == 0
        @test warm_bytes(() -> PO.backwardpass!(ddp)) == 0
        @test warm_bytes(() -> PO.forwardpass!(ddp)) == 0
        @test warm_bytes(() -> PO.cost(ddp, Z_bar)) == 0
        @test warm_bytes(() -> PO.evaluate_constraints!(conset, Z)) == 0
        @test warm_bytes(() -> PO.constraint_jacobians!(conset, Z)) == 0
        @test warm_bytes(() -> PO.max_violation(conset)) == 0
        @test warm_bytes(() -> PO.max_penalty(conset)) == 0
        @test warm_bytes(() -> PO.constraint_complementarity(conset)) == 0
        @test warm_bytes(() -> PO._al_reduced_stationarity!(ddp)) == 0
    end

    @testset "complete solve" begin
        PO.solve!(restart!(solver, initial, radius))
        bytes = @allocated PO.solve!(restart!(solver, initial, radius))
        @test bytes == 0
        @test PO.status(solver) == PO.SOLVE_SUCCEEDED
        @test PO.iterations(solver) == first_iterations
    end
    return nothing
end

# The integrations of the cached OrdinaryDiffEq integrators are those of a
# fresh solve, bit for bit (they skip re-initializing the Vern7 stage cache,
# which only dense output reads).
@testset "cached integrations equal fresh solves, $(nameof(typeof(method)))" for method in (PO.Vern7(), PO.Tsit5())
    model = Quickstart.dynamics
    int = PO.DiffEq(model; method)
    f = PO._ComponentReturnODEFunction(model, 0.5)
    for (x, u, t) in ((PO.SVector(0.1, -0.2, 0.3, 0.05), PO.SVector(0.4, -0.1), 0.0),
                      (PO.SVector(1.0, 0.5, -0.2, 0.1), PO.SVector(-0.3, 0.2), 1.5))
        fresh = PO._fresh_return_integration(int, f, x, u, t, 0.5)
        @test PO.integrate(int, model, x, u, t, 0.5) == fresh
        @test PO.integrate(int, model, x, u, t, 0.5) == fresh   # from a reused cache
    end
end

# Integrations from concurrent tasks share the pooled caches and give the
# results of sequential ones; each result is read before its cache returns to
# the pool.
@testset "cached integrations from concurrent tasks" begin
    model = Quickstart.dynamics
    int = PO.DiffEq(model)
    f = PO._ComponentReturnODEFunction(model, 0.5)
    points = [(PO.SVector(0.1i, -0.05i, 0.02i, 0.01), PO.SVector(0.03i, -0.02)) for i in 1:48]
    expected = [PO._fresh_return_integration(int, f, x, u, 0.0, 0.5) for (x, u) in points]
    for _ in 1:3
        results = Vector{eltype(expected)}(undef, length(points))
        Threads.@threads for i in eachindex(points)
            results[i] = PO.integrate(int, model, points[i]..., 0.0, 0.5)
        end
        @test results == expected
    end
end

@testset "allocations" begin
    if Threads.nthreads() == 1
        @test PO.THIRD_ORDER_EXPANSION[]
        allocation_checks()
        @testset "complete solve, OrdinaryDiffEq dynamics" begin
            solve_checks(diffeq_problem())
        end
    else
        @info "Allocation tests run with one thread only; skipped" Threads.nthreads()
        @test_skip "allocations"
    end
end
end # module
