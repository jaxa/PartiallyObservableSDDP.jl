# Shared helpers for the example scripts.

repo_root_dir() = normpath(joinpath(@__DIR__, ".."))

example_results_dir(name::AbstractString) = joinpath(repo_root_dir(), "results", name)

# Figures are optional so that tests and reference runs can skip the plotting
# dependencies. Set POSDDP_EXAMPLE_FIGURES=0 to disable them.
example_figures_enabled() = get(ENV, "POSDDP_EXAMPLE_FIGURES", "1") == "1"

function print_saved_pdf_paths(fig_paths)
    pdf_paths = String[]
    for name in propertynames(fig_paths)
        endswith(String(name), "_pdf") || continue
        value = getproperty(fig_paths, name)
        if value isa AbstractString
            isempty(value) || push!(pdf_paths, value)
        elseif value isa AbstractVector
            append!(pdf_paths, filter(!isempty, String.(value)))
        end
    end
    isempty(pdf_paths) && return nothing
    println("Saved figure PDFs:")
    for path in unique(pdf_paths)
        println("  ", path)
    end
    return nothing
end

# The Monte Carlo evaluation runs the policy of a converged solve only: any
# other status means that convergence was not confirmed.
# `allow_unconverged=true` evaluates the policy anyway, with a warning.
function check_converged(sol; allow_unconverged=false)
    sol.status == PO.SOLVE_SUCCEEDED && return true
    msg = "Solver convergence was not confirmed: $(sol.status) (max violation " *
        "$(sol.max_violation)). Check the initial guess, the scaling of the units, " *
        "the differentiability of the models, the feasibility of the constraints and " *
        "the iteration limits, or pass `allow_unconverged=true` to evaluate the " *
        "policy anyway."
    allow_unconverged || error(msg)
    @warn msg
    return false
end

# `success_count` counts the trials that ran to the end without a numerical
# error; it does not count constraint satisfaction.
function report_monte_carlo(mc_out)
    println("mc_trials_completed=", mc_out.success_count, "/", length(mc_out.trials))
    if mc_out.success_count < length(mc_out.trials)
        first_err = findfirst(tr -> tr.status == :error, mc_out.trials)
        if first_err !== nothing
            println("mc_first_error_trial=", first_err)
            println("mc_first_error_message=", mc_out.trials[first_err].message)
        end
    end
    return nothing
end
