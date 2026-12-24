# Overview figures of the examples, in a plain style for the README
# (docs/assets/*_overview.png are copies of the PNGs that the examples save
# under results/). Requires CairoMakie (examples environment only).
#
# - light-dark: (a) the measurement noise around the landmark, the state chance
#   constraint, the nominal path and 3σ position ellipses along it, predicted by
#   the solver and sampled by the closed-loop Monte Carlo runs; (b) the position
#   uncertainty along the path, predicted and sampled.
# - Earth-to-Mars and CRTBP: (a) the transfer with the thrust direction and
#   magnitude; (b) the thrust acceleration, with its chance margin and the
#   spread of the Monte Carlo runs; (c) the position uncertainty along the
#   transfer, predicted and sampled.
using CairoMakie
using LinearAlgebra

const OVERVIEW_COLORS = (nominal="#2E8CD1", estimate="#EB852E", limit="#D62728", noise="#7F7F7F")

const OVERVIEW_THEME = Theme(; fontsize=14,
    fonts=(; regular="TeX Gyre Heros Makie", bold="TeX Gyre Heros Makie Bold"),
    Axis=(; xgridvisible=false, ygridvisible=false, xtickalign=1, ytickalign=1,
        titlealign=:left, titlefont=:regular, titlesize=14),
    Axis3=(; titlealign=:left, titlefont=:regular, titlesize=14),
    Legend=(; framecolor=:gray70, labelsize=13, padding=(8, 8, 4, 4), rowgap=0, patchsize=(22, 10)))

_compact(v::Real) = isinteger(v) ? string(Int(v)) : string(v)

_successful_trials(mc_out::PO.MonteCarloResult) = begin
    trials = [trial for trial in mc_out.trials if trial.status == :ok]
    isempty(trials) && throw(ArgumentError("no successful Monte Carlo trial to plot"))
    trials
end

# nσ ellipse of a 2 × 2 covariance about a center
function _ellipse_points(center, S; nσ=3, n=100)
    F = eigen(Symmetric(Matrix(S)))
    A = F.vectors * Diagonal(sqrt.(max.(F.values, 0.0)))
    return [Point2f(center .+ nσ .* (A * [cos(θ), sin(θ)])) for θ in range(0, 2π; length=n)]
end

# Per-axis RMS over the components `idx` of a covariance, or of sample errors
_axis_rms(S, idx) = sqrt(tr(S[idx, idx]) / length(idx))
_sample_axis_rms(errors, idx) = sqrt(sum(e -> sum(abs2, e[idx]), errors) / (length(idx) * length(errors)))

# Deviation of the true state from the nominal (predicted: P + Σ) and estimation
# error of the EKF (predicted: Σ), per axis over the components `idx`
function _position_uncertainty(sol, trials, idx)
    xnom = sol.nominal_states
    N = length(xnom)
    return (;
        predicted_deviation=[_axis_rms(sol.error_covariance[k] + sol.estimated_state_covariance[k], idx) for k in 1:N],
        predicted_estimate=[_axis_rms(sol.error_covariance[k], idx) for k in 1:N],
        sampled_deviation=[_sample_axis_rms([trial.x_true[k] - xnom[k] for trial in trials], idx) for k in 1:N],
        sampled_estimate=[_sample_axis_rms([trial.x_true[k] - trial.x_est[k] for trial in trials], idx) for k in 1:N])
end

# Lines (predicted) and dots (Monte Carlo) of the position uncertainty, scaled by `scale`
function _uncertainty_curves!(ax, t, U; scale=1.0, markersize=6)
    C = OVERVIEW_COLORS
    for (pred, mc, color) in ((U.predicted_deviation, U.sampled_deviation, C.nominal),
            (U.predicted_estimate, U.sampled_estimate, C.estimate))
        lines!(ax, t, pred .* scale; color, linewidth=2)
        scatter!(ax, t, mc .* scale; color, markersize)
    end
end

_predicted_sampled_legend!(ax; position=:rt) = axislegend(ax,
    [LineElement(; color=:black, linewidth=2), MarkerElement(; color=:black, marker=:circle, markersize=6)],
    ["Predicted by the solver", "Monte Carlo"]; position, backgroundcolor=(:white, 0.9))

# Zero-order hold: the value v[k] over [t[k], t[k+1]]
function _hold(t, v)
    xs = Float64[]
    ys = Float64[]
    for k in eachindex(v)
        append!(xs, (t[k], t[k + 1]))
        append!(ys, (v[k], v[k]))
    end
    return xs, ys
end

# Thrust acceleration of each stage: nominal, nominal plus the chance margin of
# `PO.StochasticControlNorm`, and the range over the Monte Carlo runs. Scaled by `scale`.
function _thrust_panel!(ax, t, sol, trials, Tmax, probability; scale=1.0)
    C = OVERVIEW_COLORS
    ns = length(t) - 1
    m = length(sol.nominal_controls[1])
    α = sqrt(PO.chi2inv(probability, m))
    unom = [norm(sol.nominal_controls[k]) for k in 1:ns]
    margin = [norm(sol.nominal_controls[k]) + α * sqrt(max(tr(sol.feedback_gains[k] *
        sol.estimated_state_covariance[k] * sol.feedback_gains[k]'), 0.0)) for k in 1:ns]
    sampled = [[norm(trial.controls[k]) for trial in trials] for k in 1:ns]
    xs, lo = _hold(t, minimum.(sampled) .* scale)
    _, hi = _hold(t, maximum.(sampled) .* scale)
    band!(ax, xs, lo, hi; color=(C.nominal, 0.22))
    lines!(ax, _hold(t, margin .* scale)...; color=:black, linestyle=:dash, linewidth=1.3)
    lines!(ax, _hold(t, unom .* scale)...; color=C.nominal, linewidth=2)
    hlines!(ax, [Tmax * scale]; color=C.limit, linestyle=:dash, linewidth=1.5)
    return [LineElement(; color=C.nominal, linewidth=2), PolyElement(; color=(C.nominal, 0.22)),
            LineElement(; color=:black, linestyle=:dash, linewidth=1.3),
            LineElement(; color=C.limit, linestyle=:dash, linewidth=1.5)],
        ["Nominal", "Monte Carlo range", "With chance margin", "Limit"]
end

"""
    save_overview_figure(fig, outdir, stem)

Save `fig` as `<outdir>/<stem>.png` (2 pixels per unit) and `.pdf`. Returns the paths.
"""
function save_overview_figure(fig, outdir::AbstractString, stem::AbstractString)
    mkpath(outdir)
    path = joinpath(outdir, stem)
    save(path * ".png", fig; px_per_unit=2)
    save(path * ".pdf", fig)
    return [path * ".png", path * ".pdf"]
end

# ---------------------------------------------------------------------------
# Light-dark

"""
    light_dark_overview_figure(sol, mc_out, E, xf; obs_noise, landmark, y_max, probability)

`sol` is the `PO.solution_summary` of the solved problem and `mc_out` its
closed-loop Monte Carlo result. `obs_noise` gives the position measurement
covariance through `PO.evaluate(obs_noise, x, t)`; `y_max` and `probability`
are the bound and the probability of the state chance constraint y ≤ y_max.
"""
function light_dark_overview_figure(sol, mc_out::PO.MonteCarloResult, E::PO.EpochManager,
        xf::AbstractVector; obs_noise, landmark::AbstractVector, y_max::Real, probability::Real,
        ellipse_every::Real=2)
    C = OVERVIEW_COLORS
    xnom = sol.nominal_states
    N = length(xnom)
    t = cumsum([0.0; PO.knot_intervals(E)])
    trials = _successful_trials(mc_out)

    # Standard deviation of the position measurement at a position (per axis).
    σ_meas(px, py) = sqrt(PO.evaluate(obs_noise, [px, py, 0.0, 0.0], 0.0)[1, 1])

    return with_theme(OVERVIEW_THEME) do
        fig = Figure(; size=(900, 800), figure_padding=(8, 16, 8, 8))

        # (a) Plan view
        xl, yl = (-1.5, 11.5), (-1.5, 5.8)
        ax = Axis(fig[1, 1]; xlabel="x", ylabel="y", limits=(xl, yl), title="(a)")
        xs = range(xl..., length=520)
        ys = range(yl..., length=300)
        field = [σ_meas(x, y) for x in xs, y in ys]
        # Measurement noise in bands, light near the landmark
        levels = [0.01, 0.02, 0.03, 0.04, 0.06, 0.1]
        bands = contourf!(ax, xs, ys, field; levels,
            colormap=cgrad(["#FFFFFF", "#C4C4C4"], length(levels) - 1; categorical=true))
        Colorbar(fig[1, 2], bands; label="Measurement noise σ", width=10, ticks=levels,
            tickformat=v -> string.(v), ticklabelsize=12, labelsize=13)
        poly!(ax, Rect2f(xl[1], y_max, xl[2] - xl[1], yl[2] - y_max);
            color=Makie.LinePattern(; direction=Vec2f(1, 1), width=1f0, tilesize=(10, 10),
                linecolor=(C.limit, 0.14), backgroundcolor=:transparent))
        hlines!(ax, [y_max]; color=C.limit, linestyle=:dash, linewidth=1.5)
        lines!(ax, [x[1] for x in xnom], [x[2] for x in xnom]; color=C.nominal, linewidth=2.5)
        # 3σ ellipses of the position about the nominal every `ellipse_every` time
        # units: predicted by the solver (P + Σ) and sampled by the Monte Carlo runs
        predicted_style = (; color=(C.nominal, 0.18), strokecolor=C.nominal, strokewidth=1.5)
        sampled_style = (; color=:black, linestyle=:dash, linewidth=1.3)
        for τ in t[1]:ellipse_every:t[end]
            k = argmin(abs.(t .- τ))
            S_pred = (sol.error_covariance[k] + sol.estimated_state_covariance[k])[1:2, 1:2]
            poly!(ax, _ellipse_points(xnom[k][1:2], S_pred); predicted_style...)
            samples = [trial.x_true[k][1:2] for trial in trials]
            μ = sum(samples) / length(samples)
            S_mc = sum((x - μ) * (x - μ)' for x in samples) / (length(samples) - 1)
            lines!(ax, _ellipse_points(μ, S_mc); sampled_style...)
            if k < N   # the last ellipse is hidden under the target marker
                # Below the ellipse; on the way down, to the left of the path
                y_low = minimum(p[2] for p in _ellipse_points(xnom[k][1:2], S_pred))
                descending = k > argmax([x[2] for x in xnom])
                text!(ax, xnom[k][1], y_low; text="t = $(_compact(round(τ; digits=2)))", fontsize=12,
                    color=:gray20, align=descending ? (:right, :top) : (:center, :top),
                    offset=descending ? (-4, -3) : (0, -3))
            end
        end
        scatter!(ax, [landmark[1]], [landmark[2]]; marker=:circle, color="#FFC20A", strokecolor=:black,
            strokewidth=1.5, markersize=18)
        text!(ax, landmark[1] - 0.35, landmark[2]; align=(:right, :center), fontsize=14,
            text=rich("landmark\n", rich("accurate position measurements nearby"; fontsize=12, color=:gray30)))
        scatter!(ax, [xnom[1][1]], [xnom[1][2]]; color=:black, markersize=8)
        text!(ax, xnom[1][1] - 0.3, xnom[1][2]; text="start", align=(:right, :center), fontsize=13)
        scatter!(ax, [xf[1]], [xf[2]]; marker=:star5, color=:black, markersize=14)
        text!(ax, xf[1] + 0.3, xf[2]; text="target", align=(:left, :center), fontsize=13)
        axislegend(ax, [LineElement(; color=C.nominal, linewidth=2.5), PolyElement(; predicted_style...),
                LineElement(; sampled_style...), LineElement(; color=C.limit, linestyle=:dash, linewidth=1.5)],
            ["Nominal", "3σ, predicted by the solver", "3σ, Monte Carlo ($(length(trials)) runs)",
                "y ≤ $(_compact(y_max)) with probability $(probability)"];
            position=:rb, backgroundcolor=(:white, 0.9))
        rowsize!(fig.layout, 1, Aspect(1, (yl[2] - yl[1]) / (xl[2] - xl[1])))

        # (b) Position uncertainty along the path
        ax2 = Axis(fig[2, 1]; xlabel="t", ylabel="Position σ (per axis)", yscale=log10,
            yticks=[0.01, 0.03, 0.1, 0.3], ytickformat=v -> string.(v),
            limits=((t[1] - 0.2, t[end] + 0.2), (0.008, 0.6)), ygridvisible=true, title="(b)")
        lines!(ax2, t, [σ_meas(x[1], x[2]) for x in xnom]; color=C.noise, linestyle=:dash, linewidth=1.5)
        _uncertainty_curves!(ax2, t, _position_uncertainty(sol, trials, 1:2))
        text!(ax2, 0.4, 0.36; text="deviation from the nominal", fontsize=13, align=(:left, :bottom))
        text!(ax2, 0.6, 0.027; text="estimation error", fontsize=13, align=(:left, :top))
        text!(ax2, 2.4, 0.056; text="measurement noise at the nominal position", fontsize=13,
            color=:gray30, align=(:left, :bottom))
        _predicted_sampled_legend!(ax2)

        rowsize!(fig.layout, 2, Fixed(230))
        rowgap!(fig.layout, 1, 10)
        resize_to_layout!(fig)
        fig
    end
end

# ---------------------------------------------------------------------------
# Earth-to-Mars

# Planar two-body orbit through the state `x` over the time `T` (RK4)
function _two_body_orbit(μ, x, T; n=600)
    f(s) = (r3 = norm(s[1:2])^3; [s[3], s[4], -μ * s[1] / r3, -μ * s[2] / r3])
    h = T / n
    s = collect(float.(x))
    points = [Point2f(s[1], s[2])]
    for _ in 1:n
        k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2k2 + 2k3 + k4)
        push!(points, Point2f(s[1], s[2]))
    end
    return points
end

"""
    earth_mars_overview_figure(sol, mc_out, E, xf; Lsf, Tsf, μ, earth_state, Tmax,
        control_probability, terminal_sigma=nothing)

`earth_state` is the Earth's state at departure; `μ`, the states and `Tmax`
are in the problem's scaled units (length `Lsf` m, time `Tsf` s).
`terminal_sigma` is the per-axis position standard deviation of the terminal
covariance bound, drawn at the arrival in (c).
"""
function earth_mars_overview_figure(sol, mc_out::PO.MonteCarloResult, E::PO.EpochManager,
        xf::AbstractVector; Lsf::Real, Tsf::Real, μ::Real, earth_state::AbstractVector, Tmax::Real,
        control_probability::Real, terminal_sigma=nothing, arrow_length_au::Real=0.17)
    C = OVERVIEW_COLORS
    xnom = sol.nominal_states
    N = length(xnom)
    trials = _successful_trials(mc_out)
    days = cumsum([0.0; PO.knot_intervals(E)]) .* (Tsf / 86400)
    au = Lsf / 149597870700.0       # scaled length -> AU
    km = Lsf / 1e3                  # scaled length -> km
    mm_s2 = Lsf / Tsf^2 * 1e3       # scaled acceleration -> mm/s²

    return with_theme(OVERVIEW_THEME) do
        fig = Figure(; size=(900, 470), figure_padding=(8, 16, 8, 8))

        # (a) The transfer in the ecliptic plane
        ax = Axis(fig[1:2, 1]; xlabel="x (AU)", ylabel="y (AU)", aspect=DataAspect(), title="(a)",
            limits=((-2.05, 1.65), (-2.1, 1.75)))
        year = 365.25 * 86400 / Tsf
        lines!(ax, _two_body_orbit(μ, earth_state, year) .* au; color=:gray60, linewidth=1)
        lines!(ax, _two_body_orbit(μ, xf, 686.98 / 365.25 * year) .* au; color=:gray60, linewidth=1,
            linestyle=:dash)
        lines!(ax, [x[1] * au for x in xnom], [x[2] * au for x in xnom]; color=C.nominal, linewidth=2.5)
        # Thrust direction and magnitude at the start of each thrusting stage
        thrusting = [k for k in 1:N-1 if norm(sol.nominal_controls[k]) > 0.02 * Tmax]
        arrows2d!(ax, [Point2f(xnom[k][1] * au, xnom[k][2] * au) for k in thrusting],
            [Vec2f(sol.nominal_controls[k][1:2] ./ Tmax .* arrow_length_au) for k in thrusting];
            color=:gray35, shaftwidth=1, tipwidth=5, tiplength=5)
        scatter!(ax, [0.0], [0.0]; color="#FFC20A", strokecolor=:black, strokewidth=1.2, markersize=16)
        text!(ax, 0.1, -0.05; text="Sun", align=(:left, :top), fontsize=13)
        scatter!(ax, [earth_state[1] * au], [earth_state[2] * au]; color=:black, markersize=9)
        text!(ax, earth_state[1] * au, earth_state[2] * au; text="Earth\n(departure)", fontsize=13,
            align=(:right, :center), offset=(-7, 0))
        scatter!(ax, [xf[1] * au], [xf[2] * au]; marker=:star5, color=:black, markersize=14)
        text!(ax, xf[1] * au, xf[2] * au; text="Mars\n(arrival)", fontsize=13, align=(:right, :center),
            offset=(-9, 0))
        axislegend(ax, [LineElement(; color=C.nominal, linewidth=2.5),
                MarkerElement(; marker=:rtriangle, color=:gray35, markersize=10),
                LineElement(; color=:gray60, linewidth=1), LineElement(; color=:gray60, linewidth=1, linestyle=:dash)],
            ["Nominal", "Thrust direction", "Earth orbit", "Mars orbit"]; position=:cb, orientation=:horizontal,
            nbanks=2, backgroundcolor=(:white, 0.9))

        # (b) Thrust acceleration
        ax2 = Axis(fig[1, 2]; ylabel="Thrust (mm/s²)", title="(b)", ygridvisible=true)
        elements, labels = _thrust_panel!(ax2, days, sol, trials, Tmax, control_probability; scale=mm_s2)
        axislegend(ax2, elements, labels; position=(0.68, 0.6), backgroundcolor=(:white, 0.9))

        # (c) Position uncertainty along the transfer
        ax3 = Axis(fig[2, 2]; xlabel="Time (days)", ylabel="Position σ (km, per axis)", yscale=log10,
            ygridvisible=true, title="(c)", limits=(nothing, (3, 3e7)))
        U = _position_uncertainty(sol, trials, 1:2)
        _uncertainty_curves!(ax3, days, U; scale=km, markersize=5)
        k_peak = argmax(U.predicted_deviation)
        text!(ax3, days[k_peak], U.predicted_deviation[k_peak] * km; text="deviation from the nominal",
            fontsize=13, align=(:center, :bottom), offset=(0, 6))
        k_label = argmin(abs.(days .- 0.3 * days[end]))
        text!(ax3, days[k_label], minimum(U.predicted_estimate[k_label-1:k_label+1]) * km;
            text="estimation error", fontsize=13, align=(:center, :top), offset=(0, -6))
        elements = [LineElement(; color=:black, linewidth=2), MarkerElement(; color=:black, marker=:circle, markersize=6)]
        labels = ["Predicted by the solver", "Monte Carlo"]
        if terminal_sigma !== nothing
            bound = (; marker=:hline, color=C.limit, markersize=16)
            scatter!(ax3, [days[end]], [terminal_sigma * km]; bound...)
            push!(elements, MarkerElement(; bound...))
            push!(labels, "Terminal bound")
        end
        axislegend(ax3, elements, labels; position=:rb, backgroundcolor=(:white, 0.9))
        linkxaxes!(ax2, ax3)
        hidexdecorations!(ax2; grid=false, ticks=false)

        colsize!(fig.layout, 1, Relative(0.45))
        fig
    end
end

# ---------------------------------------------------------------------------
# CRTBP

# Collinear Lagrange point between `lo` and `hi` on the x axis (bisection)
function _collinear_point(μ, lo, hi)
    f(x) = x - (1 - μ) * (x + μ) / abs(x + μ)^3 - μ * (x - 1 + μ) / abs(x - 1 + μ)^3
    for _ in 1:100
        mid = (lo + hi) / 2
        sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# Ballistic CRTBP orbit through the state `s0` until its second crossing of the
# xz plane (one period of an orbit symmetric about that plane), by RK4
function _crtbp_periodic_orbit(μ, s0; h=1e-3, tmax=20.0)
    function f(s)
        x, y, z, vx, vy, vz = s
        r1 = sqrt((x + μ)^2 + y^2 + z^2)^3
        r2 = sqrt((x - 1 + μ)^2 + y^2 + z^2)^3
        return [vx, vy, vz, 2vy + x - (1 - μ) * (x + μ) / r1 - μ * (x - 1 + μ) / r2,
            -2vx + y - (1 - μ) * y / r1 - μ * y / r2, -(1 - μ) * z / r1 - μ * z / r2]
    end
    s = collect(float.(s0))
    points = [Point3f(s[1:3]...)]
    crossings = 0
    for _ in 1:round(Int, tmax / h)
        k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
        s_next = s + h / 6 * (k1 + 2k2 + 2k3 + k4)
        push!(points, Point3f(s_next[1:3]...))
        crossings += (length(points) > 2 && sign(s_next[2]) != sign(s[2]))
        s = s_next
        crossings == 2 && break
    end
    return points
end

"""
    crtbp_overview_figure(sol, mc_out, E, xf; Lsf, Tsf, μ, Tmax, control_probability)

Overview of the Earth-Moon CRTBP transfer, in the rotating frame and the
problem's scaled units (length `Lsf` m, time `Tsf` s).
"""
function crtbp_overview_figure(sol, mc_out::PO.MonteCarloResult, E::PO.EpochManager,
        xf::AbstractVector; Lsf::Real, Tsf::Real, μ::Real, Tmax::Real, control_probability::Real,
        azimuth::Real=1.75π, elevation::Real=0.1π)
    C = OVERVIEW_COLORS
    xnom = sol.nominal_states
    N = length(xnom)
    trials = _successful_trials(mc_out)
    days = cumsum([0.0; PO.knot_intervals(E)]) .* (Tsf / 86400)
    km = Lsf / 1e3
    mm_s2 = Lsf / Tsf^2 * 1e3
    moon = 1 - μ
    L1 = _collinear_point(μ, 0.5, moon - 1e-3)
    L2 = _collinear_point(μ, moon + 1e-3, 1.5)

    return with_theme(OVERVIEW_THEME) do
        fig = Figure(; size=(900, 470), figure_padding=(8, 16, 8, 8))

        # (a) The transfer in the Earth-Moon rotating frame, thrusting and coasting arcs
        left = GridLayout(fig[1:2, 1])
        ax = Axis3(left[1, 1]; xlabel="x", ylabel="y", zlabel="z", aspect=:data, title="(a)",
            azimuth, elevation, xgridcolor=(:black, 0.08), ygridcolor=(:black, 0.08),
            zgridcolor=(:black, 0.08), protrusions=(30, 30, 40, 30))
        orbit_styles = ((; color=:gray60, linewidth=1), (; color=:gray60, linewidth=1, linestyle=:dash))
        lines!(ax, _crtbp_periodic_orbit(μ, xnom[1]); orbit_styles[1]...)
        lines!(ax, _crtbp_periodic_orbit(μ, xf); orbit_styles[2]...)
        thrust_style = (; color=C.nominal, linewidth=3)
        coast_style = (; color=C.nominal, linewidth=1.6, linestyle=:dash)
        for k in 1:N-1
            style = norm(sol.nominal_controls[k]) > 0.02 * Tmax ? thrust_style : coast_style
            lines!(ax, [Point3f(xnom[k][1:3]...), Point3f(xnom[k + 1][1:3]...)]; style...)
        end
        scatter!(ax, [Point3f(moon, 0, 0)]; color=:gray55, strokecolor=:black, strokewidth=1, markersize=16)
        text!(ax, Point3f(moon, 0, 0); text="Moon", align=(:left, :bottom), offset=(8, 4), fontsize=13)
        scatter!(ax, [Point3f(L1, 0, 0), Point3f(L2, 0, 0)]; marker=:xcross, color=:black, markersize=9)
        text!(ax, [Point3f(L1, 0, 0), Point3f(L2, 0, 0)]; text=["L1", "L2"], align=(:left, :top),
            offset=(4, -4), fontsize=13)
        scatter!(ax, [Point3f(xnom[1][1:3]...)]; color=:black, markersize=9)
        text!(ax, Point3f(xnom[1][1:3]...); text="start", align=(:left, :center), offset=(7, 0), fontsize=13)
        scatter!(ax, [Point3f(xf[1:3]...)]; marker=:star5, color=:black, markersize=14)
        text!(ax, Point3f(xf[1:3]...); text="target", align=(:left, :center), offset=(8, 0), fontsize=13)
        Legend(left[2, 1], [LineElement(; thrust_style...), LineElement(; coast_style...),
                LineElement(; orbit_styles[1]...), LineElement(; orbit_styles[2]...)],
            ["Nominal, thrusting", "Nominal, coasting", "Departure orbit (L2 halo)", "Arrival orbit (L1 halo)"];
            orientation=:horizontal, nbanks=2, tellwidth=false, framevisible=false)
        rowgap!(left, 0)

        # (b) Thrust acceleration
        ax2 = Axis(fig[1, 2]; ylabel="Thrust (mm/s²)", title="(b)", ygridvisible=true)
        elements, labels = _thrust_panel!(ax2, days, sol, trials, Tmax, control_probability; scale=mm_s2)
        axislegend(ax2, elements, labels; position=(0.68, 0.6), backgroundcolor=(:white, 0.9))

        # (c) Position uncertainty along the transfer
        ax3 = Axis(fig[2, 2]; xlabel="Time (days)", ylabel="Position σ (km, per axis)", yscale=log10,
            yticks=[10, 30, 100, 300, 1000], ytickformat=v -> string.(round.(Int, v)), ygridvisible=true,
            title="(c)", limits=(nothing, (7, 3000)))
        U = _position_uncertainty(sol, trials, 1:3)
        _uncertainty_curves!(ax3, days, U; scale=km, markersize=4)
        k_peak = argmax(U.predicted_deviation)
        text!(ax3, days[k_peak], U.predicted_deviation[k_peak] * km; text="deviation from the nominal",
            fontsize=13, align=(:center, :bottom), offset=(0, 6))
        k_label = argmin(abs.(days .- 0.55 * days[end]))
        text!(ax3, days[k_label], U.predicted_estimate[k_label] * km; text="estimation error",
            fontsize=13, align=(:center, :top), offset=(0, -8))
        _predicted_sampled_legend!(ax3; position=:rb)
        linkxaxes!(ax2, ax3)
        hidexdecorations!(ax2; grid=false, ticks=false)

        colsize!(fig.layout, 1, Relative(0.45))
        fig
    end
end
