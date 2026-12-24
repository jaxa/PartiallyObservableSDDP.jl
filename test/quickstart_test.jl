# Runs examples/quickstart.jl, whose noise models define only the returning
# `evaluate` (no `evaluate!`), as the README allows for the default StaticReturn
# signature.

isdefined(Main, :PO) || (using PartiallyObservableSDDP; const PO = PartiallyObservableSDDP)
using Test, LinearAlgebra

@testset "quick start" begin
    # A module declared with `module` (unlike `Module()`) defines `eval`, which
    # @autodiff uses.
    quickstart = Core.eval(Main, :(module Quickstart end))
    redirect_stdout(devnull) do
        Base.include(quickstart, joinpath(@__DIR__, "..", "examples", "quickstart.jl"))
    end
    sol, solver, mc, xf = quickstart.sol, quickstart.solver, quickstart.mc, quickstart.xf
    @test sol.status == PO.SOLVE_SUCCEEDED
    @test sol.max_violation < 1e-7
    @test sol.nominal_states[end] ≈ xf atol=1e-7
    @test mc.success_count == length(mc.trials) == 100
    @test PO.true_state_covariance(solver) ≈ PO.error_covariance(solver) .+ PO.estimated_state_covariance(solver)
end
