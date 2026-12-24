"""
    process_noise_covariance(model::IntegratedMap, noise, x, u, t, dt; steps=8)

Integrate the nonlinear covariance ODE of `model.base` driven by `noise` over
`[t, t + dt]` with an adaptive Tsit5 solve at tolerance `1e-9`. `steps` bounds
the coarsest step to `dt / steps`, so at least that many substeps are taken.
The passed model's evaluation buffers are used directly; concurrent calls need
independent copies, as with any other evaluation of one mutable model.
"""
function process_noise_covariance(model::IntegratedMap, noise, x, u, t, dt; steps::Int=8)
    steps >= 1 || throw(ArgumentError("process noise integration steps must be positive"))
    n = length(x)
    T = promote_type(eltype(x), eltype(u), typeof(t), typeof(dt))
    iszero(dt) && return zeros(T, n, n)
    covdyn = CovariancePropagationDynamics(model.base, noise)
    initial = [collect(x); zeros(eltype(x), n * n)]
    nominal_input = collect(u)
    rhs(values, _, local_time) = collect(dynamics(covdyn, values, nominal_input, local_time))
    problem = ODEProblem{false}(rhs, initial, (t, t + dt), nothing)
    substep = dt / steps
    solution = SciMLBase.solve(problem, Tsit5(); reltol=1e-9, abstol=1e-9, dt=substep, dtmax=substep,
        save_everystep=false, save_start=false, save_end=true, dense=false, calck=false)
    Q = reshape(view(solution.u[end], n + 1:length(initial)), n, n)
    return 0.5 .* (Q + Q')
end

