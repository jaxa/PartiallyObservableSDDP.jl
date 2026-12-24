# Record the reference values of the paper's cases (test/reference/<case>.toml)
# by running the example scripts. test/reference_test.jl compares the examples
# with them within tolerances that allow for nearby local solutions. Run from
# the repository root with the examples environment:
#
#   julia -t auto --project=examples test/record_reference.jl [CASE ...]
#
# CASE is one of light_dark, earth_mars_transfer_0p01, earth_mars_transfer_0p08,
# earth_mars_transfer_0p13, crtbp_Qk500, crtbp_Qk10 (default: all of them).

ENV["POSDDP_EXAMPLE_FIGURES"] = "0"
using TOML, LinearAlgebra, Dates
# Load the package before record() runs: methods defined by a package loaded
# inside a running function are invisible to it (world age).
using PartiallyObservableSDDP

const ROOT = normpath(joinpath(@__DIR__, ".."))
const CASES = [
    "light_dark" => ("light_dark.jl", :run_light_dark, Dict{String,Any}()),
    "earth_mars_transfer_0p01" => ("earth_mars_transfer.jl", :run_earth_mars_transfer, Dict{String,Any}("gate_sigma2" => 0.01)),
    "earth_mars_transfer_0p08" => ("earth_mars_transfer.jl", :run_earth_mars_transfer, Dict{String,Any}("gate_sigma2" => 0.08)),
    "earth_mars_transfer_0p13" => ("earth_mars_transfer.jl", :run_earth_mars_transfer, Dict{String,Any}("gate_sigma2" => 0.13)),
    "crtbp_Qk500" => ("crtbp.jl", :run_crtbp, Dict{String,Any}("qk_weight" => 500.0)),
    "crtbp_Qk10" => ("crtbp.jl", :run_crtbp, Dict{String,Any}("qk_weight" => 10.0)),
]
const N_MC = 3

function record(name, file, runner, settings)
    include(joinpath(ROOT, "examples", file))
    PO = Main.PO
    kwargs = NamedTuple(Symbol(k) => v for (k, v) in settings)
    t = @elapsed result = Base.invokelatest(getfield(Main, runner); kwargs..., verbose=0, figures=false, n_mc=N_MC)
    solver, mc = result.solver, result.mc_out
    ref = Dict{String,Any}(
        "julia" => string(VERSION),
        "kernel" => string(Sys.KERNEL),
        "machine" => Sys.MACHINE,
        "cpu_name" => Sys.CPU_NAME,
        "cpu_model" => String(strip(first(Sys.cpu_info()).model)),
        "case" => name,
        "optimization_level" => Int(Base.JLOptions().opt_level),
        "recorded_at" => Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SS") * "Z",
        "third_order_expansion" => PO.THIRD_ORDER_EXPANSION[],
        "settings" => settings,
        "solver" => Dict{String,Any}(
            "status" => string(PO.status(solver)),
            "iterations" => PO.iterations(solver),
            "objective_value" => PO.objective_value(solver),
            "max_violation" => PO.max_violation(solver),
            "wall_time_s" => t),
        "trajectory" => Dict{String,Any}(
            "terminal_nominal" => Vector(result.nominal_states[end]),
            "terminal_estimated_state_covariance_diag" => diag(Matrix(result.estimated_state_covariance[end])),
            "terminal_error_covariance_diag" => diag(Matrix(result.error_covariance[end])),
            "control_norms" => [norm(u) for u in result.nominal_controls],
            "total_control_norm" => sum(norm(u) for u in result.nominal_controls),
            "feedback_gain_frobenius" => [norm(K) for K in result.feedback_gains]),
        "monte_carlo" => Dict{String,Any}(
            "n_trials" => N_MC,
            "success_count" => mc.success_count,
            "rms_terminal_error" => mc.rms_terminal_error,
            "mean_terminal_error" => mc.mean_terminal_error),
    )
    path = joinpath(ROOT, "test", "reference", name * ".toml")
    open(path, "w") do io
        println(io, "# Reference values recorded by test/record_reference.jl with this example.")
        TOML.print(io, ref; sorted=true)
    end
    println(rpad(name, 26), " ", ref["solver"]["status"], "  iterations ", ref["solver"]["iterations"],
        "  objective ", ref["solver"]["objective_value"], "  ", round(t, digits=1), " s")
    flush(stdout)
end

selected = isempty(ARGS) ? first.(CASES) : ARGS
for (name, (file, runner, settings)) in CASES
    name in selected && record(name, file, runner, settings)
end
