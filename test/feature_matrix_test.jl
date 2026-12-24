# Small light-dark problems that exercise the feature combinations the
# example scripts do not: the in-place function signature, impulsive
# maneuvers, first-order dynamics expansions and the unconstrained DDP solver.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using Test, LinearAlgebra, StaticArrays, Random

isdefined(Main, :LightDark) || include(joinpath(@__DIR__, "..", "examples", "models", "light_dark.jl"))

function _feature_problem(; N=8, model=LightDark(), sig=PO.StaticReturn(), maneuvertype=PO.CONTINUOUS,
        constrained=true, integration=PO.RK4(model), diffmethod=PO.ForwardAD(), observation_times=[1.0],
        observation=Pos(), noise=LightDarkNoise(1e-4, 1e-4, 1e-4, 0.0, 1e-8))
    model_d = noise
    model_o = observation
    model_n = PosNoise(1e-2, 1e-2, [5.0, 5.0])
    plan = PO.ObservationPlan([PO.ObservationSource(:landmark, model_o, model_n; times=observation_times,
        basis=:stage_normalized)])
    E = PO.EpochManager(; tspan=(0.0, 4.0), intervals=N-1, observation_plan=plan)
    x0 = zeros(4)
    xf = [4.0, 0.0, 0.0, 0.0]
    Σ0 = Matrix(0.01I, 4, 4)
    P0 = Matrix(0.01I, 4, 4)
    # Minimum-fuel running cost with a covariance penalty, as in the examples.
    cost = PO.StochasticMinimumFuelCost(; smoothing=1e-8, gain_weight=1.0, error_covariance_weight=1.0,
        estimated_covariance_weight=1.0)
    constraints = constrained ? [PO.StochasticControlNorm(5.0; probability=0.99, smoothing=1e-8) => :stages,
                                 PO.GoalConstraint(xf) => :terminal => (penalty_initial=10.0,)] : nothing
    return PO.Problem(model; epoch=E,
        initial_state=(nominal=x0, error_covariance=Σ0, estimated_state_covariance=P0),
        process_noise=model_d,
        objective=(stage=cost, terminal=cost),
        constraints, integration, maneuvertype, sig, diffmethod)
end

const _FEATURE_GOAL = [4.0, 0.0, 0.0, 0.0]

function _solve_al(prob; iterations=300, iterations_outer=20)
    solver = PO.ALSolver(prob; options=PO.ALSolverOptions(; iterations, iterations_outer,
        dynamics_expansion_order=2, verbose=0, show_summary=false))
    PO.solve!(solver)
    return solver
end

# A converged constrained solve reaches the goal and satisfies the constraints.
function _test_converged(solver)
    @test PO.status(solver) == PO.SOLVE_SUCCEEDED
    @test PO.max_violation(solver) < 1e-7
    @test PO.states(solver, :nominal)[end] ≈ _FEATURE_GOAL atol=1e-7
end

@testset "feature matrix" begin
    @testset "unconstrained DDP, expansion order $(order)" for order in (1, 2)
        prob = _feature_problem(; constrained=false)
        J0 = PO.objective_value(prob)
        solver = PO.DDPSolver(prob; options=PO.DDPSolverOptions(iterations=30, dynamics_expansion_order=order,
            verbose=0, show_summary=false))
        PO.solve!(solver)
        @test PO.objective_value(solver) < J0
        @test all(isfinite, reduce(vcat, PO.states(solver, :nominal)))
        @test length(PO.estimated_state_covariance(solver)) == 8
        # The second-order expansion converges; the first-order one only descends.
        order == 2 && @test PO.status(solver) == PO.SOLVE_SUCCEEDED
    end

    static = _solve_al(_feature_problem())
    @testset "AL + DDP with the static signature" begin
        _test_converged(static)
    end

    @testset "AL + DDP with the in-place signature" begin
        solver = _solve_al(_feature_problem(; sig=PO.InPlace()))
        _test_converged(solver)
        # Both signatures evaluate the same model.
        @test PO.states(solver, :nominal) ≈ PO.states(static, :nominal) rtol=1e-8
        @test PO.controls(solver, :feedback_gain) ≈ PO.controls(static, :feedback_gain) rtol=1e-8
    end

    @testset "impulsive maneuvers" begin
        solver = _solve_al(_feature_problem(; maneuvertype=PO.IMPULSIVE))
        _test_converged(solver)
        @test all(K -> size(K) == (2, 4), PO.controls(solver, :feedback_gain))
    end

    @testset "adaptive integrator" begin
        solver = _solve_al(_feature_problem(; integration=PO.DiffEq(LightDark())))
        _test_converged(solver)
        # The dynamics are polynomial, so the adaptive solve matches RK4.
        @test PO.states(solver, :nominal) ≈ PO.states(static, :nominal) rtol=1e-6
    end

    @testset "Monte Carlo is reproducible for a fixed seed" begin
        prob = _feature_problem()
        guidance = PO.LTVFeedbackGuidance(PO.controls(static, :nominal), PO.controls(static, :feedback_gain),
            PO.states(static, :nominal))
        config = PO.MonteCarloConfig(n_trials=3, show_progress=false)
        @test config.process_noise_covariance == :nonlinear_covariance_ode
        run() = PO.run_monte_carlo(prob, guidance, config; rng=Xoshiro(7))
        first_run, second_run = run(), run()
        @test first_run.success_count == 3
        @test first_run.terminal_errors == second_run.terminal_errors
        @test [r.y_meas for r in first_run.trials[1].measurements] == [r.y_meas for r in second_run.trials[1].measurements]
        errors = first_run.terminal_errors
        @test first_run.rms_terminal_error ≈ sqrt(sum(e -> sum(abs2, e), errors) / length(errors))
    end

    @testset "per-constraint options and the solution summary" begin
        prob = _feature_problem()
        solver = PO.ALSolver(prob; options=PO.ALSolverOptions(iterations=20, iterations_outer=2,
            constraint_defaults=PO.ConstraintOptions(penalty_scaling=3.0), verbose=0, show_summary=false))
        control, goal = PO.get_constraints(solver).constraints
        @test control.opts.penalty_initial == 2.0 && control.opts.penalty_scaling == 3.0   # solver default
        @test goal.opts.penalty_initial == 10.0 && goal.opts.penalty_scaling == 3.0        # given with the constraint
        PO.solve!(solver)
        summary = PO.solution_summary(solver)
        @test summary.status == PO.status(solver)
        @test length(summary.nominal_states) == 8 && length(summary.feedback_gains) == 7
        @test summary.estimated_state_covariance == PO.estimated_state_covariance(solver)
        @test summary.max_violation isa Real
        @test_throws "Unknown option" PO.ALSolver(prob; options=PO.ALSolverOptions(verbose=0,
            show_summary=false), not_an_option=true)
    end

    @testset "set_initial_guess! reaches the first rollout, $name" for (name, make) in (
            ("DDP", () -> PO.DDPSolver(_feature_problem(; constrained=false);
                options=PO.DDPSolverOptions(verbose=0, show_summary=false))),
            ("AL", () -> PO.ALSolver(_feature_problem();
                options=PO.ALSolverOptions(verbose=0, show_summary=false))))
        u = [0.1, -0.05]
        solver = make()
        PO.set_initial_guess!(solver; controls=(nominal=u, feedback_gain=zeros(2, 4)))
        PO.initialize!(PO._inner_ddp(solver))
        @test all(v -> v ≈ u, PO.controls(solver, :nominal))
        @test !iszero(PO.states(solver, :nominal)[end])
    end
end
