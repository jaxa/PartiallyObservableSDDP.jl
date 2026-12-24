# Compare the examples with the reference values recorded by
# test/record_reference.jl (test/reference/<case>.toml), one file per case in
# the paper. By default only the light-dark case is run; set
# POSDDP_FULL_REFERENCE=1 to run all of them.
#
# The solutions depend on the environment (operating system, CPU, Julia and
# package versions, optimization level), and a change in the last digits can
# lead the solver to a nearby local solution of the same problem (see
# REPRODUCIBILITY.md). The comparison therefore checks that each case converges
# to a solution of its problem close to the recorded one, not the recorded
# digits:
#
# - the solver converges, and every constraint (the chance constraints, the
#   terminal state and, in the light-dark and Earth-to-Mars cases, the terminal
#   covariance bound) holds within the solver's constraint tolerance;
# - the objective and the nominal ΔV (compared as the sum of the nominal
#   control norms; the knot intervals are equal) agree with the recorded values
#   within OBJECTIVE_RTOL and DELTA_V_RTOL;
# - every trial of a short closed-loop Monte Carlo evaluation runs to the end.
#
# POSDDP_TEST_FIGURES=1 also saves each example's figures under results/
# (needs the examples environment, which provides the plotting packages).

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using Test, TOML, LinearAlgebra

const REFERENCE_DIR = joinpath(@__DIR__, "reference")
const REFERENCE_CASES = [
    "light_dark" => ("light_dark.jl", :run_light_dark),
    "earth_mars_transfer_0p01" => ("earth_mars_transfer.jl", :run_earth_mars_transfer),
    "earth_mars_transfer_0p08" => ("earth_mars_transfer.jl", :run_earth_mars_transfer),
    "earth_mars_transfer_0p13" => ("earth_mars_transfer.jl", :run_earth_mars_transfer),
    "crtbp_Qk500" => ("crtbp.jl", :run_crtbp),
    "crtbp_Qk10" => ("crtbp.jl", :run_crtbp),
]
# Local solutions reached on different machines and at different optimization
# levels have differed by up to 1.5 % in the objective (see REPRODUCIBILITY.md).
const OBJECTIVE_RTOL = 0.03
const DELTA_V_RTOL = 0.05

function reference_cases()
    full = get(ENV, "POSDDP_FULL_REFERENCE", "0") == "1"
    return [(name, spec) for (name, spec) in REFERENCE_CASES
            if (full || name == "light_dark") && isfile(joinpath(REFERENCE_DIR, name * ".toml"))]
end

@testset "reference values" begin
    figures = get(ENV, "POSDDP_TEST_FIGURES", "0") == "1"
    ENV["POSDDP_EXAMPLE_FIGURES"] = figures ? "1" : "0"
    for (name, (file, runner)) in reference_cases()
        ref = TOML.parsefile(joinpath(REFERENCE_DIR, name * ".toml"))
        include(joinpath(@__DIR__, "..", "examples", file))
        settings = NamedTuple(Symbol(k) => v for (k, v) in get(ref, "settings", Dict()))
        # POSDDP_TEST_VERBOSE=5 prints the solver iterations (useful for the long CRTBP cases).
        verbose = parse(Int, get(ENV, "POSDDP_TEST_VERBOSE", "0"))
        result = Base.invokelatest(getfield(Main, runner); settings..., verbose, figures,
            n_mc=ref["monte_carlo"]["n_trials"])
        solver = result.solver
        tolerance = solver.opts.constraint_tolerance
        @testset "$name" begin
            @test PO.status(solver) == PO.SOLVE_SUCCEEDED
            @test PO.max_violation(solver) <= tolerance
            @test maximum(abs, result.nominal_states[end] - result.xf) <= tolerance
            @test PO.objective_value(solver) ≈ ref["solver"]["objective_value"] rtol=OBJECTIVE_RTOL
            @test sum(norm, result.nominal_controls) ≈ ref["trajectory"]["total_control_norm"] rtol=DELTA_V_RTOL
            @test result.mc_out.success_count == length(result.mc_out.trials)
        end
    end
end
