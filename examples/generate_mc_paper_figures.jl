# Monte Carlo figure for the examples: sample trajectories, nominal plan and
# control profiles, in the journal style of plot_style.jl. Requires CairoMakie
# (examples environment only).
using CairoMakie
using LinearAlgebra
using Dates

include(joinpath(@__DIR__, "plot_style.jl"))

const _MC_ACTIVE_SCREENS = Any[]

_activate_cairo_backend!() = CairoMakie.activate!()

function _activate_gl_backend!()
    try
        @eval import GLMakie
        GLMakie.activate!()
        return true
    catch err
        @warn "GLMakie is unavailable; falling back to CairoMakie display" err=sprint(showerror, err)
        CairoMakie.activate!()
        return false
    end
end

function _display_interactive!(fig)
    ok = _activate_gl_backend!()
    if ok
        scr = GLMakie.Screen()
        display(scr, fig)
        push!(_MC_ACTIVE_SCREENS, scr)
    else
        display(fig)
    end
end

function _close_all_mc_screens!()
    # Close all GLMakie windows even if this script was reloaded and local screen refs were lost.
    try
        @eval import GLMakie
        try
            GLMakie.closeall()
        catch
        end
    catch
    end
    for s in _MC_ACTIVE_SCREENS
        try
            close(s)
        catch
        end
    end
    empty!(_MC_ACTIVE_SCREENS)
    return nothing
end

_assigned_prefix_len(v) = begin
    L = length(v)
    c = 0
    for k in 1:L
        isassigned(v, k) || break
        c += 1
    end
    c
end

function _crtbp_trial_arrays(out::PO.MonteCarloResult)
    usable = Tuple{Int, eltype(out.trials)}[]
    for i in eachindex(out.trials)
        isassigned(out.trials, i) || continue
        tr = out.trials[i]
        nx_true = _assigned_prefix_len(tr.x_true)
        nu = _assigned_prefix_len(tr.controls)
        N_i = min(nx_true, nu + 1)
        N_i >= 2 || continue
        push!(usable, (N_i, tr))
    end

    if isempty(usable)
        n_err = count(tr -> tr.status != :ok, out.trials)
        throw(ArgumentError("No usable Monte Carlo trials to plot (n_total=$(length(out.trials)), n_error=$(n_err))"))
    end

    N = minimum(first, usable)
    valid_trials = [tr for (_, tr) in usable]
    n_trials = length(valid_trials)
    n = length(valid_trials[1].x_true[1])
    m = length(valid_trials[1].controls[1])

    xt = zeros(n, N, n_trials)
    u = zeros(m, N - 1, n_trials)
    for (i, tr) in enumerate(valid_trials)
        for k in 1:N
            xt[:, k, i] .= tr.x_true[k]
        end
        for k in 1:(N - 1)
            u[:, k, i] .= tr.controls[k]
        end
    end
    return (; xt, u, N, n_total=length(out.trials))
end

_default_state_labels(n::Int) = n == 4 ? ["x", "y", "vx", "vy"] :
    n == 6 ? ["x", "y", "z", "vx", "vy", "vz"] : ["x$(i)" for i in 1:n]

function _emit_figure_outputs(fig, outdir::AbstractString, stem::AbstractString, run_tag::AbstractString;
                              output_mode::Symbol=:save)
    path = joinpath(outdir, "$(stem)_$(run_tag)")
    p_png, p_pdf = path * ".png", path * ".pdf"
    if output_mode == :save
        _activate_cairo_backend!()
        save_figure(path, fig; formats=("png", "pdf"))
    elseif output_mode == :interactive
        _display_interactive!(fig)
    elseif output_mode == :both
        _activate_cairo_backend!()
        save_figure(path, fig; formats=("png", "pdf"))
        _display_interactive!(fig)
    else
        throw(ArgumentError("output_mode must be :save, :interactive, or :both"))
    end
    return p_png, p_pdf
end

function _time_unit_scale_label(time_unit::Symbol, Tsf::Real)
    if time_unit == :nd
        return (1.0 / Tsf, "t (ND)")
    elseif time_unit == :second
        return (1.0, "t (s)")
    elseif time_unit == :minute
        return (1.0 / 60.0, "t (min)")
    elseif time_unit == :hour
        return (1.0 / 3600.0, "t (hour)")
    elseif time_unit == :day
        return (1.0 / 86400.0, "t (day)")
    elseif time_unit == :year
        return (1.0 / (365.25 * 86400.0), "t (year)")
    else
        throw(ArgumentError("Unsupported time_unit=$(time_unit). Use one of :nd, :second, :minute, :hour, :day, :year"))
    end
end

function generate_mc_paper_figures(
    mc_out::PO.MonteCarloResult,
    xnom::Vector,
    unom::Vector,
    xf::AbstractVector,
    E::PO.EpochManager;
    outdir::AbstractString,
    Lsf::Real,
    Tsf::Real,
    run_tag::AbstractString = Dates.format(now(), "yyyymmdd_HHMMSS"),
    pos_dims::Vector{Int} = Int[],
    state_labels::Vector{String} = String[],
    tmax::Union{Nothing,Real} = nothing,
    output_mode::Symbol = :save,
    file_prefix::AbstractString = "mc",
    control_margin_K=nothing,
    control_margin_P=nothing,
    control_margin_alpha::Union{Nothing,Real}=nothing,
    ctrl_con=nothing,
    close_all::Bool = false,
    time_unit::Symbol = :day,
)
    mkpath(outdir)
    close_all && _close_all_mc_screens!()

    arr = _crtbp_trial_arrays(mc_out)

    n_trials = size(arr.xt, 3)
    n = size(arr.xt, 1)
    m = size(arr.u, 1)
    skipped_trials = arr.n_total - n_trials
    skipped_trials > 0 && @warn "Skipping unusable Monte Carlo trials for plotting" skipped_trials n_total=arr.n_total

    N = size(arr.xt, 2)
    if N < PO.num_knots(E)
        @warn "Plot horizon truncated to common assigned prefix across usable trials" N_plot=N N_nominal=PO.num_knots(E)
    end
    stages = 1:(N - 1)
    max_plot = min(300, n_trials)

    isempty(state_labels) && (state_labels = _default_state_labels(n))
    if isempty(pos_dims)
        pos_dims = iseven(n) ? collect(1:(n ÷ 2)) : collect(1:min(3, n))
    else
        pos_dims = [i for i in pos_dims if 1 <= i <= n]
    end
    isempty(pos_dims) && (pos_dims = collect(1:min(2, n)))
    dpos_plot = min(length(pos_dims), 3)
    dpos_plot < 2 && throw(ArgumentError("pos_dims must contain at least 2 valid state indices"))
    control_azimuth(u) = m >= 2 ? rad2deg(atan(u[2], u[1])) : 0.0
    control_elevation(u) = m >= 3 ? rad2deg(asin(u[3] / max(norm(u), 1e-12))) : 0.0
    control_input_norm(u) = norm(u)

    if tmax === nothing
        tmax = maximum(norm(unom[k]) for k in eachindex(unom))
    end

    time_scale, time_label = _time_unit_scale_label(time_unit, Tsf)
    # Knot times in working units; Tsf converts them to seconds.
    knot_times = cumsum([0.0; PO.knot_intervals(E)])
    tspan = [knot_times[k] * Tsf * time_scale for k in 1:(N - 1)]
    accel_scale, accel_label = time_unit == :nd ? (1.0, "‖u‖ (ND)") :
        (Lsf / Tsf^2 * 1e3, "‖u‖ (mm/s²)")

    # Optional margin-included nominal control norm, as in PO.StochasticControlNorm:
    # ||u|| + alpha * sqrt(tr(K * P * K')) with alpha = sqrt(chi2inv(probability, m))
    alpha_margin = control_margin_alpha
    if alpha_margin === nothing && ctrl_con !== nothing
        if hasproperty(ctrl_con, Symbol("α"))
            alpha_margin = getproperty(ctrl_con, Symbol("α"))
        elseif hasproperty(ctrl_con, :alpha)
            alpha_margin = getproperty(ctrl_con, :alpha)
        end
    end
    margin_u = Float64[]
    if control_margin_K !== nothing && control_margin_P !== nothing && alpha_margin !== nothing
        nbound = min(length(stages), length(control_margin_K), length(control_margin_P))
        for k in 1:nbound
            Ku = Matrix(control_margin_K[k])
            Pk = Matrix(control_margin_P[k])
            Su = Ku * Pk * Ku'
            sigma_u = sqrt(max(tr(Su), 0.0))
            push!(margin_u, (control_input_norm(unom[k]) + alpha_margin * sigma_u) * accel_scale)
        end
    end

    # ---- Figure 1: trajectory and control profiles ----
    # A wide planar trajectory spans the top row above the control panels;
    # otherwise the trajectory is on the left and the controls on the right.
    sample_style = (; color=MC_SAMPLE_COLOR, linewidth=pt_to_px(0.45))
    nominal_style = (; color=JGCD_COLORS[1], linewidth=pt_to_px(1.35))
    limit_style = (; color=JGCD_COLORS[4], linestyle=:dash, linewidth=pt_to_px(0.9))
    margin_style = (; color=:black, linestyle=:dash, linewidth=pt_to_px(0.9))
    target_style = (; color=:black, marker=:star5, markersize=pt_to_px(7))
    extent(d) = -(reverse(extrema(arr.xt[pos_dims[d], :, 1:max_plot]))...)
    aspect_ratio = dpos_plot == 2 ? extent(2) / extent(1) : 1.0
    wide = dpos_plot == 2 && aspect_ratio < 0.6
    nctrl = m >= 3 ? 3 : 2
    traj_h_mm = clamp(150 * aspect_ratio, 25, 60)
    fig1 = paper_figure(; width_mm=160, height_mm=wide ? traj_h_mm + 62 : nctrl == 3 ? 105 : 78)
    with_theme(jgcd_theme()) do
        pos = [[x[pos_dims[d]] for x in xnom[1:N]] for d in 1:dpos_plot]
        target = [[xf[pos_dims[d]]] for d in 1:dpos_plot]
        samples(i) = [arr.xt[pos_dims[d], :, i] for d in 1:dpos_plot]
        pos_label(d) = "$(state_labels[pos_dims[d]]) (ND)"
        traj_cell = wide ? fig1[1, 1:nctrl] : fig1[1:nctrl, 1]
        ctrl_cell(i) = wide ? fig1[2, i] : fig1[i, 2]
        ax11 = if dpos_plot == 3
            Axis3(traj_cell; xlabel=pos_label(1), ylabel=pos_label(2), zlabel=pos_label(3),
                aspect=:data, protrusions=(40, 4, 24, 4), viewmode=:fit)
        else
            Axis(traj_cell; xlabel=pos_label(1), ylabel=pos_label(2), aspect=DataAspect())
        end
        for i in 1:max_plot
            lines!(ax11, samples(i)...; sample_style...)
        end
        lines!(ax11, pos...; nominal_style...)
        scatter!(ax11, target...; target_style...)

        xlabel = wide ? time_label : ""
        ax12 = Axis(ctrl_cell(1); xlabel, ylabel="α (deg)")
        ax13 = m >= 3 ? Axis(ctrl_cell(2); xlabel, ylabel="β (deg)") : nothing
        ax14 = Axis(ctrl_cell(nctrl); xlabel=time_label, ylabel=accel_label)
        if !wide
            for ax in filter(!isnothing, [ax12, ax13])
                hidexdecorations!(ax; grid=false, ticks=false)
            end
        end
        for ax in filter(!isnothing, [ax12, ax13])
            linkxaxes!(ax, ax14)
        end
        for i in 1:max_plot
            stairs!(ax12, tspan, [control_azimuth(arr.u[:, k, i]) for k in stages]; step=:center, sample_style...)
            m >= 3 && stairs!(ax13, tspan, [control_elevation(arr.u[:, k, i]) for k in stages]; step=:center, sample_style...)
            stairs!(ax14, tspan, [norm(arr.u[:, k, i]) * accel_scale for k in stages]; step=:center, sample_style...)
        end
        stairs!(ax12, tspan, [control_azimuth(unom[k]) for k in stages]; step=:center, nominal_style...)
        m >= 3 && stairs!(ax13, tspan, [control_elevation(unom[k]) for k in stages]; step=:center, nominal_style...)
        stairs!(ax14, tspan, [norm(unom[k]) * accel_scale for k in stages]; step=:center, nominal_style...)
        isempty(margin_u) || stairs!(ax14, tspan[1:length(margin_u)], margin_u; step=:center, margin_style...)
        hlines!(ax14, [tmax * accel_scale]; limit_style...)

        entries = Any[LineElement(; nominal_style...), LineElement(; sample_style..., linewidth=pt_to_px(1.0)),
            MarkerElement(; target_style...)]
        labels = ["Nominal", "Monte Carlo samples", "Target"]
        if !isempty(margin_u)
            push!(entries, LineElement(; margin_style...))
            push!(labels, "Nominal + chance margin")
        end
        push!(entries, LineElement(; limit_style...))
        push!(labels, "Control limit")
        Legend(wide ? fig1[3, 1:nctrl] : fig1[nctrl + 1, 1:2], entries, labels;
            orientation=:horizontal, tellwidth=false, tellheight=true)
        if wide
            rowsize!(fig1.layout, 1, Fixed(mm_to_px(traj_h_mm)))
        else
            colsize!(fig1.layout, 1, Relative(0.52))
        end
        colgap!(fig1.layout, mm_to_px(6))
        rowgap!(fig1.layout, mm_to_px(2))
    end

    p1_png, p1_pdf = _emit_figure_outputs(fig1, outdir, "$(file_prefix)_trajectory_control", run_tag; output_mode=output_mode)
    return (;
        trajectory_control_png=p1_png,
        trajectory_control_pdf=p1_pdf,
    )
end
