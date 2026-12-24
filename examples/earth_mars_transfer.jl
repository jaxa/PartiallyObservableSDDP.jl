# Earth-to-Mars low-thrust transfer with Earth-based range / range-rate
# navigation.
#
#   julia --project=examples examples/earth_mars_transfer.jl [1|2|3]
#
# The optional argument selects the proportional execution-error level
# (1: 0.01, 2: 0.08, 3: 0.13; default 0.13). Set POSDDP_EXAMPLE_FIGURES=0 to
# skip figures.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using LinearAlgebra, StaticArrays, Random

isdefined(Main, :TwoBody) || include(joinpath(@__DIR__, "models", "earth_mars_transfer.jl"))
include(joinpath(@__DIR__, "util.jl"))
if example_figures_enabled()
    include(joinpath(@__DIR__, "generate_mc_paper_figures.jl"))
    include(joinpath(@__DIR__, "overview_figures.jl"))
end

function earth_mars_noise_sigma2_from_args(args)
    isempty(args) && return 0.13, "noise2_0p13"
    key = args[1]
    key == "1" && return 0.01, "noise2_0p01"
    key == "2" && return 0.08, "noise2_0p08"
    key == "3" && return 0.13, "noise2_0p13"
    throw(ArgumentError("earth_mars_transfer.jl expects optional argument 1, 2, or 3"))
end

# Reference planet trajectory from a state at `epoch0`, sampled on the grid of `Eref`.
function planet_reference(model, Eref, x_ref; backward=false)
    N = PO.num_knots(Eref)
    dts = PO.knot_intervals(Eref)
    t0 = backward ? PO.grid_end_time(Eref) : PO.grid_start_time(Eref)
    Z = PO.SampledTrajectory([@SVector zeros(4) for _ in 1:N], [@SVector zeros(2) for _ in 1:N];
        t0=t0, dt=backward ? -dts : dts)
    PO.rollout!(PO.StaticReturn(), PO.IntegratedMap(model, PO.DiffEq(model)), Z, SVector{4}(x_ref))
    return [Vector(PO.state(Z[i])) for i in 1:N]
end

"""
    build_earth_mars_transfer(; N=40, gate_sigma2=0.13)

Belief-space problem for the Earth-to-Mars transfer. `gate_sigma2` is the
shutoff error σ_sh of the Gates execution-error model (0.01, 0.08 and 0.13 in
the paper). Returns the problem and the quantities the Monte Carlo stage and
the figures need.
"""
function build_earth_mars_transfer(; N=40, gate_sigma2=0.13)
    # Scaling (length in 1e11 m, time in 1e7 s)
    AU = 149597870700.0
    Lsf = 1e11
    Tsf = 1e7
    ϵ = 1e-8

    # Epochs. 2007-04-10T00:00:00 UTC as TDB seconds past J2000, converted with
    # SPICE.utc2et and the NAIF leap-second kernel naif0012.tls.
    tof_days = 348.79
    equinox = PO.EphemerisEpoch(2.2943526518564868e8)
    departure = equinox
    arrival = equinox + tof_days * PO.days

    # Dynamics
    model = TwoBody(1.32712442099e20 * (Tsf^2 / Lsf^3))
    n, m = PO.dims(model)

    # Working time is ephemeris time divided by Tsf.
    chart = PO.AffineTimeChart(0.0, Tsf)

    # Earth and Mars reference trajectories (two-body propagation of fixed states)
    Ee = PO.EpochManager(; tspan=(equinox, equinox + 1.0 * PO.years), intervals=N-1, chart)
    Em = PO.EpochManager(; tspan=(arrival - 687.0 * PO.days, arrival), intervals=N-1, chart)
    x0_earth = [-0.94052 * AU / Lsf, -0.34502 * AU / Lsf, 9.7746e3 * Tsf / Lsf, -28.078e3 * Tsf / Lsf]
    xf_mars = [-1.1543 * AU / Lsf, 1.1829 * AU / Lsf, -16.427e3 * Tsf / Lsf, -14.861e3 * Tsf / Lsf]
    earth_pv = planet_reference(model, Ee, x0_earth)
    earth_interp = [LinearInterpolation(PO.ephemeris_times(Ee) ./ Tsf, [pv[i] for pv in earth_pv]) for i in 1:n]

    # Observation and execution-error models. The Gates parameters are given
    # per unit time and scaled by the square root of the control interval, so
    # changing N changes the noise of each interval as well as the time grid.
    # Gates2DNoise(σ_res, σ_sh, σ_ap, σ_pt, ε): resolution and shutoff errors
    # along the thrust, autopilot and pointing errors across it; `gate_sigma2`
    # is the shutoff error σ_sh (0.13 = 13 %).
    et0 = PO.ephemeris_time(departure)
    etf = PO.ephemeris_time(arrival)
    s = sqrt(PO.grid_intervals(PO.EpochManager(; tspan=(departure, arrival), intervals=N-1, chart))[1])
    model_d = Gates2DNoise(1e-6 * Tsf^2 / Lsf * s, gate_sigma2 * s, 1e-6 * Tsf^2 / Lsf * s, deg2rad(0.5) * s, ϵ)
    model_o = RangeAndRangeRate(et0 / Tsf, etf / Tsf, earth_interp, 0.0)
    model_n = RangeAndRangeRateNoise(1e5 / Lsf, 1.0 * Tsf / Lsf)

    # Time grid: three measurements per control interval
    plan = PO.ObservationPlan([PO.ObservationSource(:earth_station, model_o, model_n;
        times=[1/3, 2/3, 1.0], basis=:stage_normalized)])
    E = PO.EpochManager(; tspan=(departure, arrival), intervals=N-1, substeps=3, chart, observation_plan=plan)

    # Boundary conditions
    σr0 = 1e4 / Lsf
    σv0 = 100 * Tsf / Lsf
    σrf = sqrt(1e11) * 1e3 / Lsf
    σvf = 100 * Tsf / Lsf
    r_sep = 6678e3 / Lsf
    v_sep = -1e3 * Tsf / Lsf
    θ = 0.0
    x0 = [-0.94052 * AU / Lsf + r_sep * cos(θ),
          -0.34502 * AU / Lsf + r_sep * sin(θ),
          9.7746e3 * Tsf / Lsf - v_sep * sin(θ),
          -28.078e3 * Tsf / Lsf + v_sep * cos(θ)]
    xf = xf_mars
    Σ0 = Diagonal([σr0^2, σr0^2, σv0^2, σv0^2])
    P0 = Diagonal([σr0^2, σr0^2, σv0^2, σv0^2])
    Pf = Diagonal([σrf^2, σrf^2, σvf^2, σvf^2])

    # Objective and constraints
    ρu = 0.999
    Tmax = 1e-3 * Tsf * Tsf / Lsf
    cost = PO.StochasticMinimumFuelCost(; smoothing=ϵ, gain_weight=2.0)
    ctrl_con = PO.StochasticControlNorm(Tmax; probability=ρu, smoothing=ϵ, n, m)
    goal_nom = PO.GoalConstraint(xf)
    goal_cov = PO.LogSchattenMaxApprox(Pf; order=8)   # bound on the true-state covariance P + Σ

    # Augmented Lagrangian penalties: unbounded growth, and a small initial
    # penalty on the terminal covariance bound.
    penalty = PO.ConstraintOptions(penalty_max=1e40)
    cov_penalty = PO.ConstraintOptions(penalty_initial=2e-6, penalty_max=1e40)
    prob = PO.Problem(model; epoch=E,
        initial_state=(nominal=x0, error_covariance=Matrix(Σ0), estimated_state_covariance=Matrix(P0)),
        process_noise=model_d,
        objective=(stage=cost, terminal=cost),
        constraints=[ctrl_con => :stages => penalty, goal_nom => :terminal => penalty,
                     goal_cov => :terminal => cov_penalty],
        integration=PO.DiffEq(model),
        sig=PO.StaticReturn(),
        initial_guess=(controls=(nominal=zeros(m), feedback_gain=zeros(m, n)),))

    # The figures read the control constraint's chance margin, the Earth's
    # orbit and the terminal covariance bound.
    return (; prob, E, n, m, xf, Tmax, ctrl_con, Lsf, Tsf,
        μ=model.μ, earth_state=x0_earth, control_probability=ρu, terminal_sigma=σrf)
end

function run_earth_mars_transfer(; N=40, gate_sigma2=0.13, run_label="noise2_" * replace(string(gate_sigma2), "." => "p"), n_mc=500, verbose=3,
        iterations=20000, figures=example_figures_enabled(), output_mode=:save,
        outdir=example_results_dir("earth_to_mars"), rng_seed=1, allow_unconverged=false)
    (; prob, E, n, m, xf, Tmax, ctrl_con, Lsf, Tsf, μ, earth_state, control_probability, terminal_sigma) =
        build_earth_mars_transfer(; N, gate_sigma2)
    # Augmented Lagrangian DDP; the other settings are the solver defaults. The
    # trust region bounds ‖D δu‖ with D = diag(I, 0.1 I), so a step of the
    # feedback-gain entries can be ten times larger than one of the nominal
    # control.
    opts = PO.ALSolverOptions(
        iterations = iterations,
        automatic_control_scaling = false,
        control_trust_region_scale = diagm([ones(m); 1e-1 * ones(n*m)]),
        verbose = verbose,
    )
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
        use_measurement_noise = true,
        store_covariance = false,
    )
    mc_out = PO.run_monte_carlo(prob, guidance, mc_cfg; rng=Xoshiro(rng_seed))
    report_monte_carlo(mc_out)

    fig_paths = nothing
    if figures
        fig_paths = generate_mc_paper_figures(mc_out, sol.nominal_states, sol.nominal_controls, xf, E;
            outdir=outdir, Lsf=Lsf, Tsf=Tsf, pos_dims=[1, 2],
            run_tag="$(run_label)_N$(N)_mc$(n_mc)", output_mode=output_mode, file_prefix="earth_mars_mc",
            control_margin_K=sol.feedback_gains, control_margin_P=sol.estimated_state_covariance, ctrl_con=ctrl_con,
            close_all=true, time_unit=:day)
        if output_mode in (:save, :both)
            # The figure in the README
            overview = save_overview_figure(earth_mars_overview_figure(sol, mc_out, E, xf;
                    Lsf, Tsf, μ, earth_state, Tmax, control_probability, terminal_sigma),
                outdir, "earth_mars_overview_$(run_label)_N$(N)_mc$(n_mc)")
            fig_paths = merge(fig_paths, (; overview_png=filter(endswith(".png"), overview),
                overview_pdf=filter(endswith(".pdf"), overview)))
        end
        print_saved_pdf_paths(fig_paths)
    end

    return (; solver, prob, E, sol..., mc_out, xf, Tmax, fig_paths)
end

if abspath(PROGRAM_FILE) == @__FILE__
    gate_sigma2, run_label = earth_mars_noise_sigma2_from_args(ARGS)
    run_earth_mars_transfer(; gate_sigma2, run_label)
end
