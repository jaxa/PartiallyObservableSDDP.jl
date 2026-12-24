@doc raw""" ```julia
struct ALSolver <: ConstrainedSolver{T}
```
Augmented Lagrangian (AL) is a standard tool for constrained optimization. For a trajectory optimization problem of the form:
```math
\begin{aligned}
  \min_{x_{0:N},u_{0:N-1}} \quad & \ell_f(x_N) + \sum_{k=0}^{N-1} \ell_k(x_k, u_k, dt) \\
  \textrm{s.t.}            \quad & x_{k+1} = f(x_k, u_k), \\
                                 & g_k(x_k,u_k) \leq 0, \\
                                 & h_k(x_k,u_k) = 0.
\end{aligned}
```
AL methods form the following augmented Lagrangian function:
```math
\begin{aligned}
    \ell_f(x_N) + &λ_N^T c_N(x_N) + c_N(x_N)^T I_{\mu_N} c_N(x_N) \\
           & + \sum_{k=0}^{N-1} \ell_k(x_k,u_k,dt) + λ_k^T c_k(x_k,u_k) + c_k(x_k,u_k)^T I_{\mu_k} c_k(x_k,u_k)
\end{aligned}
```
This function is then minimized with respect to the primal variables using any
unconstrained minimization solver (e.g. iLQR). After a local minimum is found, the AL
method updates the Lagrange multipliers lambda and the penalty terms mu and repeats the
unconstrained minimization. AL methods have superlinear convergence as long as the
penalty term mu is updated each iteration.
"""

struct ALSolver{T,S} <: ConstrainedSolver{T}
    opts::AbstractSolverOptions{T}
    stats::AbstractSolverStats{T}
    ddp::S
    logger::SolverLogging.Logger
end

function _build_ALSolver(
        prob::Problem{T},
        opts::AbstractSolverOptions=ALSolverOptions{T}(),
        stats::AbstractSolverStats=ALSolverStats{T}(parent=solvername(ALSolver));
        use_static=usestaticdefault(get_model(prob)[1]),
        # Internal: `prob.model` is already a stage batch owned by this solver;
        # otherwise the inner DDP prepares one.
        _owned_transitions::Bool=false,
        kwarg_opts...
    ) where {T}
    set_options!(opts; kwarg_opts...)
    validate_constraint_senses(prob.constraints, :AugmentedLagrangian; allow_conic=true)

    # Build Augmented Lagrangian Objective. The AL problem itself is never
    # evaluated (the inner DDP solver owns the stage batch), so it references
    # the source maps without copying them.
    alobj = ALObjective{T}(prob.obj)
    nx,nu = dims(prob)
    prob_al = _owned_problem(prob, prob.model, alobj, ConstraintList(nx,nu))

    ddp = _build_DDPSolver(prob_al, opts, stats; use_static=use_static, _owned_transitions)
    initialize!(alobj.conset, prob.constraints, ddp.common.Z, ddp.opts, alobj.alcost, ddp.common.Efull)

    # Build the solver. The inner DDP solver holds the same options and stats
    # objects (see `getproperty(::ALSolver, ...)` below).
    ddp.opts === opts && ddp.stats === stats ||
        error("the inner DDP solver must share the AL options and stats")
    solver = ALSolver(opts, stats, ddp, default_al_logger())
    reset!(solver)
    initialize!(get_ddp(solver))
    return solver
end

# `opts` and `stats` are abstractly typed fields. The inner DDP solver stores
# the same objects with concrete types, so read them through it: every
# `solver.opts.x` and `stats(solver).x` of the outer loop is then inferred
# instead of dispatching at runtime (which would box the solver and each scalar
# it reads or writes).
@inline function Base.getproperty(solver::ALSolver{<:Any,<:DDPSolver}, name::Symbol)
    name === :opts && return getfield(getfield(solver, :ddp), :opts)
    name === :stats && return getfield(getfield(solver, :ddp), :stats)
    return getfield(solver, name)
end

function default_al_logger()
    lg = SolverLogging.Logger()
    setentry(lg, "iter", Int, width=6)
    setentry(lg, "AL", Int, level=2, width=5)
    setentry(lg, "cost", level=2)
    setentry(lg, "cmax", level=3, width=10)
    setentry(lg, "mu_max", level=4, width=10)
    setentry(lg, "info", String, width=40)
    return lg
end

# Getters
for method in (:(dims), :(state_dim), :(errstate_dim), :(control_dim),
              :(trajectory), :(get_objective), :(get_model),
              :(get_initial_state))
    @eval $method(solver::ALSolver) = $method(solver.ddp)
end
solvername(::Type{<:ALSolver}) = :AugmentedLagrangian
get_ddp(solver::ALSolver) = solver.ddp
get_constraints(solver::ALSolver) = solver.ddp.obj.conset
stats(solver::ALSolver) = solver.stats
options(solver::ALSolver) = solver.opts
getlogger(solver::ALSolver) = solver.logger

summary_algorithm_diagnostics(solver::ALSolver) = (
    "Final Riccati factorization" => _final_riccati_diagnostic(solver),
)

# Methods
function reset!(solver::ALSolver)
    opts = options(solver)
    reset!(stats(solver), opts.iterations, solvername(solver))
    reset!(solver.ddp)

    # Reset constraints
    conset = get_constraints(solver)
    reset!(conset)
end

function cost(solver::ALSolver, Z=trajectory(solver))
    ddp = get_ddp(solver)
    J = cost(ddp, Z)
    return J
end

"Maximum constraint violation of the current trajectory."
function max_violation(solver::ALSolver)
    evaluate_constraints!(get_constraints(solver), trajectory(solver))
    max_violation(get_constraints(solver))
end
