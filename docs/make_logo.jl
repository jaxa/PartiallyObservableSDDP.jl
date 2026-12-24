# Draw the package logo: belief covariances shrinking along a trajectory arrow, in
# the Julia colours. At each of two stations, a green core is the estimated-state
# covariance P̂, a purple halo the estimation-error covariance P̃, and a blue outline
# the total covariance P̂ + P̃; the red arrow is the trajectory.
#
#     julia --project=examples docs/make_logo.jl
#
# writes docs/assets/logo.svg (used by the README) and logo.png.
# The soft glow is many thin translucent ellipses spaced like a Gaussian, not a blur
# filter, so the SVG renders the same everywhere.

using CairoMakie
using CairoMakie.Colors: red, green, blue, RGBA

const OUTDIR = joinpath(@__DIR__, "assets")

const BLUE, RED, GREEN, PURPLE =
    colorant"#4063D8", colorant"#CB3C33", colorant"#389826", colorant"#9558B2"

# Trajectory: a cubic Bezier curve on the unit square.
const CTRL = (Point2f(0.14, 0.30), Point2f(0.40, 0.56), Point2f(0.56, 0.42), Point2f(0.86, 0.70))
const LINE_WIDTH = 11                 # px on a 512 px canvas
const HEAD_LENGTH, HEAD_HALF_WIDTH = 0.075, 0.042

# Stations along the trajectory: (curve parameter, size factor).
const STATIONS = ((0.30, 1.0), (0.74, 0.55))
const SIZE = 1.0                      # overall size of the ellipses
# Semi-axes at size factor 1 and the tilt relative to the trajectory direction.
const HALO_AXES, HALO_TILT = (0.21, 0.125), 0.08     # P̃ (purple) and P̂ + P̃ (blue)
const CORE_AXES, CORE_TILT = (0.125, 0.090), -0.25   # P̂ (green)
const OUTLINE_WIDTH = 2.2

curve(s) = (1 - s)^3 * CTRL[1] + 3(1 - s)^2 * s * CTRL[2] + 3(1 - s) * s^2 * CTRL[3] + s^3 * CTRL[4]
tangent(s) = 3(1 - s)^2 * (CTRL[2] - CTRL[1]) + 6(1 - s) * s * (CTRL[3] - CTRL[2]) + 3s^2 * (CTRL[4] - CTRL[3])

ellipse(c, a, b, θ; n=100) = [Point2f(c[1] + a * cos(t) * cos(θ) - b * sin(t) * sin(θ),
                                      c[2] + a * cos(t) * sin(θ) + b * sin(t) * cos(θ))
                              for t in range(0, 2π; length=n)]

# Soft Gaussian glow from N translucent layers; fmin > 0 keeps only the outer part (a halo).
function glow!(ax, c, a, b, θ, color; opacity, fmin=0.0, N=60)
    for u in range(0.03, 0.97; length=N)
        f = min(1.0, sqrt(-2log(u)) / 2.6)
        f < fmin && continue
        poly!(ax, ellipse(c, a * f, b * f, θ; n=64); color=(color, opacity / N), strokewidth=0)
    end
end

function station!(ax, s, k)
    d = tangent(s)
    θ = atan(d[2], d[1])
    c = curve(s)
    ha, hb, hθ = HALO_AXES[1] * k, HALO_AXES[2] * k, θ + HALO_TILT
    ca, cb, cθ = CORE_AXES[1] * k, CORE_AXES[2] * k, θ + CORE_TILT
    cc = c + Point2f(-0.012k, 0.004k)
    glow!(ax, c, ha, hb, hθ, PURPLE; opacity=1.6, fmin=0.42)
    glow!(ax, cc, ca, cb, cθ, GREEN; opacity=1.35)
    lines!(ax, ellipse(c, 0.80ha, 0.80hb, hθ); color=(PURPLE, 0.85), linewidth=OUTLINE_WIDTH)
    lines!(ax, ellipse(cc, 0.80ca, 0.80cb, cθ); color=(GREEN, 0.85), linewidth=OUTLINE_WIDTH)
    lines!(ax, ellipse(c, 0.97ha, 0.93hb, hθ); color=(BLUE, 0.9), linewidth=OUTLINE_WIDTH - 0.2)
end

# The head sits on the curve's last stretch and the line ends inside it.
function arrow!(ax)
    tip = curve(1.0)
    ss = range(1.0, 0.5; length=2000)
    s_base = ss[findfirst(t -> hypot((curve(t) - tip)...) >= HEAD_LENGTH, ss)]
    s_end = ss[findfirst(t -> hypot((curve(t) - tip)...) >= 0.45HEAD_LENGTH, ss)]
    lines!(ax, curve.(range(0, s_end; length=160)); color=RED, linewidth=LINE_WIDTH, linecap=:round)
    base = curve(s_base)
    u = (tip - base) / hypot((tip - base)...)
    n = Point2f(-u[2], u[1])
    poly!(ax, [tip, base + HEAD_HALF_WIDTH * n, base - HEAD_HALF_WIDTH * n]; color=RED, strokewidth=0)
end

function logo_figure(background)
    fig = Figure(; size=(512, 512), backgroundcolor=background, figure_padding=0)
    ax = Axis(fig[1, 1]; backgroundcolor=background, aspect=DataAspect())
    for (s, k) in STATIONS
        station!(ax, s, 1.45 * 0.7 * SIZE * k)
    end
    arrow!(ax)
    limits!(ax, 0, 1, 0, 1)
    hidedecorations!(ax)
    hidespines!(ax)
    return fig
end

# CairoMakie darkens stacked translucent layers in a transparent PNG, so recover colour
# and alpha from renders on white and on black.
function save_transparent_png(path; px_per_unit=1)
    W = Makie.colorbuffer(logo_figure(:white); px_per_unit)
    B = Makie.colorbuffer(logo_figure(:black); px_per_unit)
    img = map(W, B) do w, b
        # Float32 first: the 8-bit fixed-point channels would wrap around on subtraction.
        rw, gw, bw = Float32(red(w)), Float32(green(w)), Float32(blue(w))
        rb, gb, bb = Float32(red(b)), Float32(green(b)), Float32(blue(b))
        a = clamp(1 - ((rw - rb) + (gw - gb) + (bw - bb)) / 3, 0f0, 1f0)
        a < 1f-3 ? RGBA{Float32}(0, 0, 0, 0) :
            RGBA{Float32}(clamp(rb / a, 0, 1), clamp(gb / a, 0, 1), clamp(bb / a, 0, 1), a)
    end
    save(path, img)
end

mkpath(OUTDIR)
save(joinpath(OUTDIR, "logo.svg"), logo_figure(:transparent))
save_transparent_png(joinpath(OUTDIR, "logo.png"); px_per_unit=1)
println("wrote ", joinpath(OUTDIR, "logo.svg"), " and logo.png")
