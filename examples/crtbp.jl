# Partially observable transfer in the Earth-Moon circular restricted
# three-body problem with Earth-based range / range-rate navigation.
#
#   julia --project=examples examples/crtbp.jl [1|2]
#
# The optional argument selects the covariance weight in the running cost
# (1: 10, 2: 500; default 10). Set POSDDP_EXAMPLE_FIGURES=0 to skip figures.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using LinearAlgebra, StaticArrays, Random

isdefined(Main, :CRTBP) || include(joinpath(@__DIR__, "models", "crtbp.jl"))
include(joinpath(@__DIR__, "util.jl"))
if example_figures_enabled()
    include(joinpath(@__DIR__, "generate_mc_paper_figures.jl"))
    include(joinpath(@__DIR__, "overview_figures.jl"))
end

function crtbp_qk_from_args(args)
    isempty(args) && return 10.0, "Qk_10p0"
    key = args[1]
    key == "1" && return 10.0, "Qk_10p0"
    key == "2" && return 500.0, "Qk_500p0"
    throw(ArgumentError("crtbp.jl expects optional argument 1 or 2"))
end

"""
    build_crtbp(; N=120, TOF=4.4, qk_weight=10.0)

Belief-space problem for the CRTBP transfer. Returns the problem and the
quantities the Monte Carlo stage and the figures need.
"""
function build_crtbp(; N=120, TOF=4.4, qk_weight=10.0)
    # Nondimensional Earth-Moon units
    Tsf = 27.321661 * 86400.0 / 2 / pi
    Lsf = 384400.0e3
    smooth_eps = 1e-8

    # Models
    model = CRTBP(0.01215058426994)
    model_d = Gates3DNoise(1e-6 * Tsf^2 / Lsf, 0.01, 1e-6 * Tsf^2 / Lsf, deg2rad(0.5), smooth_eps)
    model_o = CRTBPRangeAndRangeRate()
    model_n = CRTBPRangeAndRangeRateNoise(1.0e5 / Lsf, 1.0 * Tsf / Lsf)
    n, m = PO.dims(model)

    # Time grid: one range / range-rate measurement at the end of each stage
    plan = PO.ObservationPlan([PO.ObservationSource(:earth_station, model_o, model_n;
        times=[1.0], basis=:stage_normalized)])
    E = PO.EpochManager(; tspan=(0.0, TOF), intervals=N-1, observation_plan=plan)

    # Boundary conditions
    x0 = [1.160797311, 0.0, -0.122697, 0.0, -0.207683284, 0.0]
    xf = [0.848710153, 0.0, 0.173890, 0.0, 0.263500947, 0.0]
    Tmax = 1.5 / 2000.0 * Tsf^2 / Lsf
    σr0 = 1.0e4 / Lsf
    σv0 = 1.0e-1 * Tsf / Lsf
    Σ0 = Diagonal([σr0^2, σr0^2, σr0^2, σv0^2, σv0^2, σv0^2])
    P0 = Diagonal([σr0^2, σr0^2, σr0^2, σv0^2, σv0^2, σv0^2])

    # Objective and constraints
    ρu = 0.999
    cost = PO.StochasticMinimumFuelCost(; smoothing=smooth_eps, gain_weight=2.0,
        error_covariance_weight=qk_weight, estimated_covariance_weight=qk_weight)
    ctrl_con = PO.StochasticControlNorm(Tmax; probability=ρu, smoothing=smooth_eps)
    goal_nom = PO.GoalConstraint(xf)

    prob = PO.Problem(model; epoch=E,
        initial_state=(nominal=x0, error_covariance=Matrix(Σ0), estimated_state_covariance=Matrix(P0)),
        process_noise=model_d,
        objective=(stage=cost, terminal=cost),
        constraints=[ctrl_con => :stages, goal_nom => :terminal],
        integration=PO.DiffEq(model),
        sig=PO.StaticReturn(),
        initial_guess=(controls=(nominal=zeros(m), feedback_gain=zeros(m, n)),))

    # The figures read the mass parameter and the control chance level.
    return (; prob, E, n, m, xf, Tmax, Lsf, Tsf, μ=model.μ, control_probability=ρu)
end

function run_crtbp(; N=120, TOF=4.4, qk_weight=10.0, run_label="Qk_" * replace(string(qk_weight), "." => "p"), n_mc=500, verbose=3,
        figures=example_figures_enabled(), output_mode=:save,
        outdir=example_results_dir("crtbp"), rng_seed=1, allow_unconverged=false)
    (; prob, E, n, m, xf, Tmax, Lsf, Tsf, μ, control_probability) = build_crtbp(; N, TOF, qk_weight)
    # Augmented Lagrangian DDP; the other settings are the solver defaults.
    opts = PO.ALSolverOptions(automatic_control_scaling=false, verbose=verbose)
    solver = PO.ALSolver(prob; options=opts)
    PO.solve!(solver)
    sol = PO.solution_summary(solver)
    check_converged(sol; allow_unconverged)

    # Closed-loop Monte Carlo
    guidance = PO.LTVFeedbackGuidance(sol.nominal_controls, sol.feedback_gains, sol.nominal_states)
    mc_cfg = PO.MonteCarloConfig(
        n_trials = n_mc,
        show_progress = false,
        guidance_state = :estimate,
        use_process_noise = true,
        process_noise_covariance = :nonlinear_covariance_ode,
        process_noise_ode_steps = 32,
        use_measurement_noise = true,
        store_covariance = false,
    )
    mc_out = PO.run_monte_carlo(prob, guidance, mc_cfg; rng=Xoshiro(rng_seed))
    report_monte_carlo(mc_out)

    fig_paths = nothing
    if figures
        fig_paths = generate_mc_paper_figures(mc_out, sol.nominal_states, sol.nominal_controls, xf, E;
            outdir=outdir, Lsf=Lsf, Tsf=Tsf, pos_dims=[1, 2, 3],
            run_tag="$(run_label)_N$(N)_mc$(n_mc)", output_mode=output_mode, file_prefix="crtbp_mc",
            close_all=true, time_unit=:day)
        if output_mode in (:save, :both)
            # The figure in the README
            overview = save_overview_figure(crtbp_overview_figure(sol, mc_out, E, xf;
                    Lsf, Tsf, μ, Tmax, control_probability),
                outdir, "crtbp_overview_$(run_label)_N$(N)_mc$(n_mc)")
            fig_paths = merge(fig_paths, (; overview_png=filter(endswith(".png"), overview),
                overview_pdf=filter(endswith(".pdf"), overview)))
        end
        print_saved_pdf_paths(fig_paths)
    end

    return (; solver, prob, E, sol..., mc_out, xf, Tmax, fig_paths)
end

if abspath(PROGRAM_FILE) == @__FILE__
    qk_weight, run_label = crtbp_qk_from_args(ARGS)
    run_crtbp(; qk_weight, run_label)
end
