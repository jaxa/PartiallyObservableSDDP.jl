# Light-dark domain example: minimum-fuel belief-space planning with
# stochastic control and state constraints, followed by a closed-loop
# Monte Carlo evaluation of the optimized feedback policy.
#
#   julia --project=examples examples/light_dark.jl
#
# Set POSDDP_EXAMPLE_FIGURES=0 to skip the figures.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using LinearAlgebra, StaticArrays, Random

isdefined(Main, :LightDark) || include(joinpath(@__DIR__, "models", "light_dark.jl"))
include(joinpath(@__DIR__, "util.jl"))
if example_figures_enabled()
    include(joinpath(@__DIR__, "generate_mc_paper_figures.jl"))
    include(joinpath(@__DIR__, "overview_figures.jl"))
end

"""
    build_light_dark(; N=50)

Belief-space problem for the light-dark domain. Returns the problem and the
quantities the Monte Carlo stage and the figures need.
"""
function build_light_dark(; N=50)
    # Models
    model = LightDark()
    model_d = LightDarkNoise(1e-6, 1e-6, 1e-6, deg2rad(0.0), 1e-8)
    model_o = Pos()
    model_n = PosNoise(1e-2, 1e-2, [5.0, 5.0])
    n, m = PO.dims(model)

    # Time grid: N control nodes over 10 s, one position measurement at the
    # end of every control interval.
    plan = PO.ObservationPlan([PO.ObservationSource(:landmark, model_o, model_n;
        times=[1.0], basis=:stage_normalized)])
    E = PO.EpochManager(; tspan=(0.0, 10.0), intervals=N-1, observation_plan=plan)

    # Boundary conditions
    x0 = [0.0, 0.0, 0.0, 0.0]
    xf = [10.0, 0.0, 0.0, 0.0]
    Σ0 = Diagonal([0.04, 0.04, 0.01, 0.01])   # initial estimation-error covariance
    P0 = Diagonal([0.04, 0.04, 0.01, 0.01])   # initial estimated-state covariance
    Pf = Diagonal([2e-4, 2e-4, 1e-2, 1e-2])   # terminal true-state covariance bound (P + Σ)

    # Objective and constraints
    ρu = 0.999      # control-norm chance level
    ρx = 0.999      # state chance level
    Tmax = 2.0
    α = [0.0, 1.0, 0.0, 0.0]
    β = 3.0
    ϵ = 1e-8        # smoothing of the control norm
    cost = PO.StochasticMinimumFuelCost(; smoothing=ϵ, gain_weight=2.0)
    ctrl_con = PO.StochasticControlNorm(Tmax; probability=ρu, smoothing=ϵ, n, m)
    state_con = PO.LinearStateChanceConstraint(α, β; probability=ρx)
    goal_nom = PO.GoalConstraint(xf)
    goal_cov = PO.LogSchattenMaxApprox(Pf; order=8)

    prob = PO.Problem(model; epoch=E,
        initial_state=(nominal=x0, error_covariance=Matrix(Σ0), estimated_state_covariance=Matrix(P0)),
        process_noise=model_d,
        objective=(stage=cost, terminal=cost),
        constraints=[ctrl_con => :stages, state_con => :stages, goal_nom => :terminal, goal_cov => :terminal],
        integration=PO.RK4(model),
        sig=PO.StaticReturn(),
        initial_guess=(controls=(nominal=zeros(m), feedback_gain=zeros(m, n)),))

    # The figures read the control constraint's chance margin, the measurement
    # noise field and the state constraint.
    return (; prob, E, n, m, xf, Tmax, ctrl_con, Lsf=1.0, Tsf=1.0,
        obs_noise=model_n, landmark=model_n.landmark_pos, y_max=β, y_probability=ρx)
end

function run_light_dark(; N=50, n_mc=500, verbose=3, figures=example_figures_enabled(),
        output_mode=:save, outdir=example_results_dir("light_dark"), rng_seed=1,
        allow_unconverged=false)
    (; prob, E, n, m, xf, Tmax, ctrl_con, Lsf, Tsf, obs_noise, landmark, y_max, y_probability) =
        build_light_dark(; N)
    # Augmented Lagrangian DDP; the other settings are the solver defaults.
    opts = PO.ALSolverOptions(
        iterations = 10000,
        iterations_outer = 200,
        safeguard_enabled = false,
        verbose = verbose,
    )
    solver = PO.ALSolver(prob; options=opts)
    PO.solve!(solver)
    sol = PO.solution_summary(solver)
    check_converged(sol; allow_unconverged)

    # Closed-loop Monte Carlo with the optimized affine policy and an EKF
    guidance = PO.LTVFeedbackGuidance(sol.nominal_controls, sol.feedback_gains, sol.nominal_states)
    mc_cfg = PO.MonteCarloConfig(
        n_trials = n_mc,
        show_progress = false,
        guidance_state = :estimate,
        use_process_noise = true,
        process_noise_covariance = :nonlinear_covariance_ode,
        use_measurement_noise = true,
        store_covariance = false,
    )
    mc_out = PO.run_monte_carlo(prob, guidance, mc_cfg; rng=Xoshiro(rng_seed))
    report_monte_carlo(mc_out)

    fig_paths = nothing
    if figures
        fig_paths = generate_mc_paper_figures(mc_out, sol.nominal_states, sol.nominal_controls, xf, E;
            outdir=outdir, Lsf=Lsf, Tsf=Tsf, pos_dims=[1, 2],
            run_tag="N$(N)_mc$(n_mc)", output_mode=output_mode, file_prefix="light_dark_mc",
            control_margin_K=sol.feedback_gains, control_margin_P=sol.estimated_state_covariance, ctrl_con=ctrl_con,
            close_all=true, time_unit=:nd)
        if output_mode in (:save, :both)
            # The figure at the top of the README
            overview = save_overview_figure(light_dark_overview_figure(sol, mc_out, E, xf;
                obs_noise, landmark, y_max, probability=y_probability), outdir, "light_dark_overview_N$(N)_mc$(n_mc)")
            fig_paths = merge(fig_paths, (; overview_png=filter(endswith(".png"), overview),
                overview_pdf=filter(endswith(".pdf"), overview)))
        end
        print_saved_pdf_paths(fig_paths)
    end

    return (; solver, prob, E, sol..., mc_out, xf, Tmax, fig_paths)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_light_dark()
end
