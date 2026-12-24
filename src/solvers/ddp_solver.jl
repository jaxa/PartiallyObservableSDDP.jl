struct DDPSolver{L,O,SO,SS,Nx,Ne,Nu,T,V,KP} <: UnconstrainedSolver{T}
    model::L
    obj::O

    opts::SO
    stats::SS

    common::DDPSolverCommon{Nx,Ne,Nu,T,V,KP}
    logger::SolverLogging.Logger
end

function _build_DDPSolver(
    prob::Problem{T},
    opts::AbstractSolverOptions=DDPSolverOptions{T}(),
    stats::AbstractSolverStats=DDPSolverStats{T}(parent=solvername(DDPSolver));
    use_static::Val{USE_STATIC}=usestaticdefault(get_model(prob)[1]),
    dynamics_diffmethod::Union{Nothing,DiffMethod}=opts.dynamics_diffmethod,
    # Internal: `prob` already holds a stage batch prepared for this solver
    # (see `_solver_stage_transitions`), so do not copy it again.
    _owned_transitions::Bool=false,
    kwarg_opts...
    ) where {T, USE_STATIC}

    # Unspecified: the stage maps' own method (analytic expansions for belief maps).
    dynamics_diffmethod === nothing && (dynamics_diffmethod = default_diffmethod(first(get_model(prob))))
    set_options!(opts; dynamics_diffmethod=dynamics_diffmethod, kwarg_opts...)
    _, control_dimension = uniform_problem_dimensions(prob, :DDP)
    normalize_control_scale!(opts, T, control_dimension)

    common,Nx,Ne,Nu,V,KP = get_common_params(prob, use_static; dynamics_expansion_order=opts.dynamics_expansion_order)

    lg = SolverLogging.Logger()
    setentry(lg, "iter", Int, width=6)
    setentry(lg, "cost", level=2)
    setentry(lg, "expected", level=2)
    setentry(lg, "dJ", level=2)
    setentry(lg, "dJ/expected", level=2)
    setentry(lg, "grad", level=2)
    setentry(lg, "log10(Delta)", level=3)
    setentry(lg, "info", String, width=40)

    model = _solver_stage_maps(_owned_transitions ? prob.model :
        _solver_stage_transitions(prob; derivative_order=opts.dynamics_expansion_order))
    L = typeof(model)
    O = typeof(prob.obj)
    SO = typeof(opts)
    SS = typeof(stats)
    solver = DDPSolver{L,O,SO,SS,Nx,Ne,Nu,T,V,KP}(
        model, prob.obj, opts, stats, common, lg
    )
    reset!(solver)
    return solver
end

# Getters
state_dim(solver::DDPSolver, k::Integer) = solver.common.stage_state_dims[k]
control_dim(solver::DDPSolver, k::Integer) = solver.common.stage_control_dims[k]
@inline trajectory(solver::DDPSolver) = solver.common.Z
@inline get_objective(solver::DDPSolver) = solver.obj
solvername(::Type{<:DDPSolver}) = :DDP

function _validate_dynamics_storage(solver::DDPSolver, order=solver.opts.dynamics_expansion_order)
    order in (1, 2) || throw(ArgumentError("dynamics_expansion_order must be 1 or 2."))
    all(D -> isempty(D.hess_f) == (order == 1), solver.common.D) ||
        throw(ArgumentError("dynamics_expansion_order is fixed when a DDP solver is constructed; " *
            "rebuild the solver with dynamics_expansion_order=$order; belief-model storage is configured automatically."))
    return nothing
end

vectype(::DDPSolver{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,V}) where V = V

function reset!(solver::DDPSolver)
    return _reset!(solver)
end

"""
    dynamics_expansion!(sig, diff, model, D, Z)

Evaluate the expansion of the dynamics about the trajectory `Z`, storing the
result in `D`.
"""
function dynamics_expansion!(solver::DDPSolver, Z=solver.Z)
    _validate_dynamics_storage(solver)
    diff = solver.opts.dynamics_diffmethod
    D = solver.common.D
    model = solver.model
    sig = dynamics_signature(solver)

    # Dispatch once per call, not once per knot: binding `jac!` to a
    # conditional function value would make every threaded call dynamic and
    # heap-allocate the AD intermediates. The function-typed barrier below
    # keeps static dispatch inside the loop.
    if solver.opts.dynamics_expansion_order == 1
        _threaded_dynamics_jacobians!(jacobian!, sig, diff, model, D, Z)
    else
        _threaded_dynamics_jacobians!(jacobian_and_derivative!, sig, diff, model, D, Z)
    end
end

# `diff` is an abstractly typed option (`Union{Nothing,DiffMethod}`) and only
# passed on: without specializing on it the call from `dynamics_expansion!`
# resolves statically instead of boxing the trajectory `Z`.
function _threaded_dynamics_jacobians!(jac!::F, sig, @nospecialize(diff), model, D, Z) where {F}
    _foreach_knot(eachindex(D)) do k
        jac!(sig, diff, model[k], D[k], Z[k])
    end
    return nothing
end

