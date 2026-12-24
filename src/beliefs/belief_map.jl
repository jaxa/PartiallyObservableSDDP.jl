"""
    FullBeliefMap(base, noise, observations, observation_noises, schedule;
                     representation=FullCovariance(), kwargs...)

A discrete transition of the nominal state, `error_covariance = Cov(x - x̂)`,
and `estimated_state_covariance = Cov(x̂)`. Under the model's assumption that
x̂ and x - x̂ are uncorrelated, their sum is `true_state_covariance = Cov(x)`.
The word Full describes these modeled quantities; `FullCovariance()`, the only
supported representation, describes dense matrix storage.

Every observation scheduled by `schedule` is executed. Native covariance
feedback supports held inputs or first-only impulses. Combining an impulse
with held or persistent inputs, including a time-rate control, is unsupported.
"""
abstract type FullBeliefMap{R} <: AbstractDiscreteMap end

FullBeliefMap(args...; representation=FullCovariance(), kwargs...) =
    _full_belief_map(representation, args...; kwargs...)

_full_belief_map(::FullCovariance, args...; kwargs...) =
    _DenseFullBeliefMap(args...; kwargs...)

function _bundle_belief_expansions!(bundle!, D, Ds, cache, nominal, persistent_inputs)
    nx = state_dim(nominal)
    # The lower rows carry only persistent inputs between observation substeps.
    # Each original input column therefore retains its own application policy.
    for expansion in Ds
        fill!(view(expansion.jac_f, nx + 1:size(expansion.jac_f, 1), :), zero(eltype(expansion.jac_f)))
        for j in persistent_inputs
            expansion.jac_f[nx + j, nx + j] = one(eltype(expansion.jac_f))
        end
    end
    bundle!(D, Ds, cache, false)
    return nothing
end

struct CovariancePropagationDynamics{CD<:AbstractContinuousDynamics, DN<:AbstractProcessNoise, DE<:DynamicsExpansion, FE<:DynamicsNoiseExpansion,ST} <: AbstractContinuousDynamics
    base::CD
    model_dyn_noise::DN
    D::DE
    F::FE
    storage::ST

    function CovariancePropagationDynamics(model::CD, model_dyn_noise::DN) where {CD<:AbstractContinuousDynamics, DN<:AbstractProcessNoise}
        _belief_nominal_dimensions(model, model_dyn_noise)
        D = DynamicsExpansion{Float64}(model)
        F = DynamicsNoiseExpansion{Float64}(model_dyn_noise)

        DE = typeof(D)
        FE = typeof(F)
        storage = _propagation_storage(model, true)
        new{CD, DN, DE, FE,typeof(storage)}(model, model_dyn_noise, D, F, storage)
    end

end

struct StateTransitionPropagationDynamics{CD<:AbstractContinuousDynamics, DE<:DynamicsExpansion,ST} <: AbstractContinuousDynamics
    base::CD
    D::DE
    n::Int
    m::Int
    storage::ST

    function StateTransitionPropagationDynamics(model::CD) where {CD<:AbstractContinuousDynamics}
        n, m = dims(model)
        D = DynamicsExpansion{Float64}(model)
        DE = typeof(D)
        storage = _propagation_storage(model, false)
        new{CD, DE,typeof(storage)}(model, D, n, m, storage)
    end
end

struct FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS} <: AbstractDiscreteMap
    Dn::Vector{DynamicsExpansion{T,Nx,Nu}}
    Fn::Vector{DynamicsNoiseExpansion{T,Nx,Nu,Nw}}
    Hs::HsT
    Rs::RsT
    obs_schedule::OS
    is_impulsive::Bool

    # each obs. dim
    ny::Vector{Int}

    ## buffer
    # estimation error
    Wchol::NTuple{Nobs, Matrix{T}}
    Z::NTuple{Nobs, Matrix{T}}
    CA::NTuple{Nobs, Matrix{T}}
    WinvC::NTuple{Nobs, Matrix{T}}
    WinvCA::NTuple{Nobs, Matrix{T}}
    WinvWx::NTuple{Nobs, Array{T,3}}
    WinvWx_c::NTuple{Nobs, Array{T,3}}
    WinvCG::NTuple{Nobs, Matrix{T}}

    U_bar_total::Vector{Matrix{T}}
    U_bar::Vector{NTuple{Nobs, Matrix{T}}}
    U_bar_tr::NTuple{Nobs, Matrix{T}}
    C::Vector{NTuple{Nobs, Matrix{T}}}
    Gamma::Vector{NTuple{Nobs, Matrix{T}}}
    PXi::Vector{NTuple{Nobs, Matrix{T}}}

    # estimates
    G::Vector{Matrix{T}}
    P_tilde_pre::Vector{Matrix{T}}
    Lambdapre::Vector{Matrix{T}}
    Lambda::Vector{Matrix{T}}
    P_tilde_next::Vector{Matrix{T}}
    P_tilde_nGamma::Vector{NTuple{Nobs, Matrix{T}}}
    S::Vector{Matrix{T}}
    P_hat_next::Vector{Matrix{T}}

    Inx::Diagonal{T, Vector{T}}
    Iny::NTuple{Nobs, Diagonal{T, Vector{T}}}
    Mxx::Matrix{T}
    Mxxi::NTuple{Nobs, Matrix{T}}
    Myxi::NTuple{Nobs, Matrix{T}}
    Myy::NTuple{Nobs, Matrix{T}}
    Myy2::NTuple{Nobs, Matrix{T}}

    workspace_pool::CovarianceWorkspacePool{FullCovarianceDerivativeCache{T}}

    add_stochastic_terms::Bool

    function FullPlanningCovarianceUpdateMap(Dn::Vector{DynamicsExpansion{T,Nx,Nu}},
                                    Fn::Vector{DynamicsNoiseExpansion{T,Nx,Nu,Nw}},
                                    Hs::NTuple{Nobs, Vector{<:ObservationsExpansion{T}}},
                                    Rs::NTuple{Nobs, Vector{<:ObservationsNoiseExpansion{T}}},
                                    ny::Vector{Int},
                                    obs_schedule::OS;
                                    is_impulsive::Bool=false,
                                    workspace_pool=nothing,
                                    derivative_order::Int=2,
                                    add_stochastic_terms::Bool=false) where {T, Nx, Nu, Nw, Nobs,OS}
        Ndt = length(obs_schedule.dts)

        Wchol = ntuple(k->zeros(T, ny[k], ny[k]), Nobs)
        Z = ntuple(k->zeros(T, ny[k], Nx), Nobs)
        CA = ntuple(k->zeros(T, ny[k], Nx), Nobs)
        WinvC = ntuple(k->zeros(T, ny[k], Nx), Nobs)
        WinvCA = ntuple(k->zeros(T, ny[k], Nx), Nobs)
        WinvWx = ntuple(k->zeros(T, ny[k], ny[k], Nx), Nobs)
        WinvWx_c = ntuple(k->zeros(T, ny[k], ny[k], Nx), Nobs)
        WinvCG = ntuple(k->zeros(T, ny[k], Nw), Nobs)

        U_bar_total = [zeros(T, Nx, Nx) for i =1:Ndt]
        U_bar = [ntuple(_->zeros(T, Nx, Nx), Nobs) for i =1:Ndt]
        U_bar_tr = ntuple(_->zeros(T, Nx, Nx), Nobs)
        C = [ntuple(k->zeros(T, ny[k], Nx+ny[k]+2*Nw), Nobs) for i =1:Ndt]
        Gamma = [ntuple(k->zeros(T, Nx, Nx+ny[k]+2*Nw), Nobs) for i =1:Ndt]
        PXi = [ntuple(k->Matrix(1.0I(Nx+ny[k]+2*Nw)), Nobs) for i =1:Ndt]

        G = [zeros(T, Nx, 2*Nw) for i =1:Ndt]
        P_tilde_pre = [zeros(T, Nx, Nx) for i =1:Ndt]
        Lambdapre = [zeros(T, Nx, Nx) for i =1:Ndt]
        Lambda = [zeros(T, Nx, Nx) for i =1:Ndt]
        P_tilde_nGamma = [ntuple(k->zeros(T, Nx, Nx+ny[k]+2*Nw), Nobs) for i =1:Ndt]
        S = [zeros(T, Nx, Nx) for i =1:Ndt]
        P_tilde_next = [zeros(T, Nx, Nx) for i =1:Ndt+1]
        P_hat_next = [zeros(T, Nx, Nx) for i =1:Ndt+1]

        Inx = Diagonal(ones(T, Nx))
        Iny = ntuple(k->Diagonal(ones(T, ny[k])), Nobs)
        Mxx = zeros(T,Nx,Nx)
        Mxxi = ntuple(k->zeros(T, Nx, Nx+ny[k]+2*Nw), Nobs)
        Myxi = ntuple(k->zeros(T, ny[k], Nx+ny[k]+2*Nw), Nobs)
        Myy = ntuple(k->zeros(T, ny[k], ny[k]), Nobs)
        Myy2 = ntuple(k->zeros(T, ny[k], ny[k]), Nobs)

        workspace_pool = workspace_pool === nothing ?
            CovarianceWorkspacePool(FullCovarianceDerivativeCache{T}, ny, derivative_order; dimensions=(Nx, Nu, Nw)) :
            _validated_workspace_pool(workspace_pool, FullCovarianceDerivativeCache{T}, ny, derivative_order; dimensions=(Nx, Nu, Nw))

        new{T,typeof(Hs),typeof(Rs),Nx,Nu,Nw,Nobs,OS}(Dn, Fn, Hs, Rs, obs_schedule, is_impulsive, ny,
        Wchol, Z, CA, WinvC, WinvCA, WinvWx, WinvWx_c, WinvCG, U_bar_total, U_bar, U_bar_tr, C, Gamma, PXi, G, P_tilde_pre, Lambdapre, Lambda, P_tilde_next, P_tilde_nGamma, S, P_hat_next,
        Inx, Iny, Mxx, Mxxi, Myxi, Myy, Myy2, workspace_pool, add_stochastic_terms)
    end
end

@inline function _make_zn_cache(::Type{T}, ::StaticReturn, ::Val{Nx}, ::Val{Nu}) where {T,Nx,Nu}
    z0 = SVector{Nx+Nu,T}(ntuple(_ -> zero(T), Nx + Nu))
    return KnotPoint{Nx,Nu}(z0, 0.0, 0.0)
end

@inline function _make_zn_cache(::Type{T}, ::FunctionSignature, ::Val{Nx}, ::Val{Nu}) where {T,Nx,Nu}
    return KnotPoint{Nx,Nu}(zeros(T, Nx), zeros(T, Nu), 0.0, 0.0)
end

struct _DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM,ST,ZN} <: FullBeliefMap{FullCovariance}
    model_dyn_nominal ::DD
    model_dyn_cov     ::FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}
    model_dyn_noise   ::DN
    model_obs         ::OT   # tuple of observation models
    model_obs_noise   ::ONT  # tuple of observation-noise models
    D                 ::DynamicsExpansion{T,Nx,Nu}
    Dcache            ::DynamicsExpansion{T,Nx,Nu}
    is_impulsive      ::Bool
    sig               ::SIG
    diffmethod        ::DM
    # Concrete (a type parameter): an abstract knot type would make every call
    # that takes it a runtime dispatch.
    zn_cache          ::ZN
    storage           ::ST

    function _DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}(
        model_dyn_nominal::DD,
        model_dyn_cov    ::FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS},
        model_dyn_noise  ::DN,
        model_obs        ::OT,
        model_obs_noise  ::ONT,
        D                ::DynamicsExpansion{T,Nx,Nu},
        Dcache           ::DynamicsExpansion{T,Nx,Nu},
        is_impulsive     ::Bool,
        sig              ::SIG,
        diffmethod       ::DM,
        zn_cache         ::KnotPoint{Nx,Nu};
        storage=nothing
        ) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
        storage === nothing && (storage = _belief_storage(model_dyn_nominal, FullCovariance(), true))
        return new{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM,typeof(storage),typeof(zn_cache)}(
            model_dyn_nominal, model_dyn_cov, model_dyn_noise,
            model_obs, model_obs_noise, D, Dcache, is_impulsive, sig, diffmethod, zn_cache, storage
            )
    end

    function _DenseFullBeliefMap(::Type{T}, ddyn::DD, model_dyn_noise::DN, model_obs_vec::Vector{<:AbstractObservation}, model_obs_noise_vec::Vector{<:AbstractObservationNoise}, obs_schedule::OS; sig=StaticReturn(), diffmethod=ForwardAD(), add_stochastic_terms=false, derivative_order::Int=2, workspace_pool=nothing) where {T, DD<:AbstractDiscreteMap, DN<:AbstractProcessNoise, OS<:StaticObservationSchedule}
        # The belief expansions are assembled from ForwardAD derivatives of the
        # component models.
        diffmethod isa ForwardAD || throw(ArgumentError(
            "belief maps differentiate their component models with ForwardAD(); got $(diffmethod)"))
        Nobs = _check_nominal_covariance_inputs(model_obs_vec, model_obs_noise_vec, obs_schedule)
        Nx,Nu,Nw = _belief_nominal_dimensions(ddyn, model_dyn_noise)
        Ndt = length(obs_schedule.dts)
        is_impulsive = _belief_impulse_mode(ddyn)

        Dn = [DynamicsExpansion{T}(ddyn) for i = 1:Ndt]
        Fn = [DynamicsNoiseExpansion{T}(model_dyn_noise; derivative_order) for i = 1:Ndt+1]

        # obtain the number of each observation
        nobs = count_obs(obs_schedule)
        Hs = ntuple(Nobs) do k
            nk = nobs[k]
            if nk == 0
                Vector{ObservationsExpansion{T}}()
            else
                v = Vector{ObservationsExpansion{T}}(undef, nk)
                @inbounds for i in 1:nk
                    v[i] = ObservationsExpansion{T}(model_obs_vec[k]; derivative_order=derivative_order + 1)
                end
                v
            end
        end
        Rs = ntuple(Nobs) do k
            nk = nobs[k]
            if nk == 0
                Vector{ObservationsNoiseExpansion{T}}()
            else
                v = Vector{ObservationsNoiseExpansion{T}}(undef, nk)
                @inbounds for i in 1:nk
                    v[i] = ObservationsNoiseExpansion{T}(model_obs_noise_vec[k]; derivative_order)
                end
                v
            end
        end

        # obtain indices of each valid observation
        ny = Int[output_dim(model_obs_vec[k]) for k = 1:Nobs]

        # covariance dynamics constructor
        model_dyn_cov = FullPlanningCovarianceUpdateMap(Dn, Fn, Hs, Rs, ny, obs_schedule; is_impulsive=is_impulsive, add_stochastic_terms=add_stochastic_terms, derivative_order=derivative_order, workspace_pool=workspace_pool)

        D = DynamicsExpansion{T}(ddyn)
        Dcache = DynamicsExpansion{T}(ddyn)
        model_obs = ntuple(k->model_obs_vec[k], Nobs)
        model_obs_noise = ntuple(k->model_obs_noise_vec[k], Nobs)
        zn_cache = _make_zn_cache(T, sig, Val(Nx), Val(Nu))

        storage = _belief_storage(ddyn, FullCovariance(), true)
        new{T,DD,DN,typeof(Hs),typeof(Rs),typeof(model_obs),typeof(model_obs_noise),OS,Nx,Nu,Nw,Nobs,Ndt,typeof(sig),typeof(diffmethod),typeof(storage),typeof(zn_cache)}(ddyn, model_dyn_cov, model_dyn_noise, model_obs, model_obs_noise, D, Dcache, is_impulsive, sig, diffmethod, zn_cache, storage)
    end
end

_nominal_covariance_scalar_type(obs_schedule::StaticObservationSchedule{T}) where {T} = T

function _check_nominal_covariance_inputs(model_obs_vec, model_obs_noise_vec, obs_schedule)
    Nobs = length(model_obs_vec)
    length(model_obs_noise_vec) == Nobs || throw(ArgumentError("model_obs_vec and model_obs_noise_vec must have the same length"))
    size(obs_schedule.obs_available, 2) == Nobs || throw(ArgumentError("observation count must match size(obs_schedule.obs_available, 2)"))
    return Nobs
end

function _DenseFullBeliefMap(
    ddyn::DD,
    model_dyn_noise::DN,
    model_obs_vec::Vector{<:AbstractObservation},
    model_obs_noise_vec::Vector{<:AbstractObservationNoise},
    obs_schedule::OS;
    T=_nominal_covariance_scalar_type(obs_schedule),
    sig=StaticReturn(),
    diffmethod=ForwardAD(),
    add_stochastic_terms=false,
    derivative_order::Int=2,
    ) where {DD<:AbstractDiscreteMap, DN<:AbstractProcessNoise, OS<:StaticObservationSchedule}
    return _DenseFullBeliefMap(T, ddyn, model_dyn_noise, model_obs_vec, model_obs_noise_vec, obs_schedule;
        sig=sig, diffmethod=diffmethod, add_stochastic_terms=add_stochastic_terms, derivative_order=derivative_order)
end

control_dim(::FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}) where {T,HsT,RsT,Nx,Nu,Nw,Nobs,OS} = Nu + Nx*Nu
state_dim(::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu}) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu} = Nx + 2*Nx^2
control_dim(model::_DenseFullBeliefMap) = control_dim(model.model_dyn_cov)

function Base.copy(m::FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}; workspace_pool=nothing) where {T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}

    # ────────────────────────────────────────────────────────────────
    # 1. Copy the per-substep dynamics and process-noise expansions.
    # ────────────────────────────────────────────────────────────────
    Dn  = [copy(d) for d in m.Dn]
    Fn  = [copy(f) for f in m.Fn]

    # ────────────────────────────────────────────────────────────────
    # 2. Per-observation vectors: copy each element so models do not
    #    overwrite each other’s data.
    # ────────────────────────────────────────────────────────────────
    Hs = ntuple(Val(Nobs)) do i
        xs = m.Hs[i]
        H  = eltype(xs)
        ys = Vector{H}(undef, length(xs))
        map!(copy, ys, xs)
        ys
    end
    Rs = ntuple(Val(Nobs)) do i
        xs = m.Rs[i]
        R  = eltype(xs)
        ys = Vector{R}(undef, length(xs))
        map!(copy, ys, xs)
        ys
    end

    # ────────────────────────────────────────────────────────────────
    # 3. Isolate mutable workspaces across model and solver copies.
    #    Typed copying preserves first-order-only allocation choices.
    # ────────────────────────────────────────────────────────────────
    # Workspaces are scratch: a copy starts from an empty private pool unless
    # the caller passes the pool of its model-copy batch.
    workspace_pool === nothing && (workspace_pool = _private_workspace_pool(m.workspace_pool))

    # Construct the new model (re-use the inner constructor)
    return FullPlanningCovarianceUpdateMap(
        Dn, Fn, Hs, Rs, m.ny, m.obs_schedule;
        is_impulsive = m.is_impulsive,
        workspace_pool = workspace_pool,
        derivative_order = m.workspace_pool.derivative_order,
        add_stochastic_terms = m.add_stochastic_terms
    )
end

function _copy_planning_belief(m::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, context::ModelCopyContext) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}

    ## 1 ── prepare private nominal dynamics and numerical workspaces
    model_dyn_nominal = copy_model(m.model_dyn_nominal, context)

    ## 2 ── copy the covariance dynamics
    cov = m.model_dyn_cov
    order = something(context.derivative_order, cov.workspace_pool.derivative_order)
    pool = _context_workspace_pool(cov.workspace_pool, context; derivative_order=order)
    if order != cov.workspace_pool.derivative_order
        # Rebuild directly at the requested order; never allocate the source's
        # derivative scratch only to discard it. Retained caches start empty.
        return _DenseFullBeliefMap(T, model_dyn_nominal, deepcopy(m.model_dyn_noise),
            AbstractObservation[deepcopy(o) for o in m.model_obs],
            AbstractObservationNoise[deepcopy(r) for r in m.model_obs_noise],
            cov.obs_schedule; sig=m.sig, diffmethod=m.diffmethod,
            add_stochastic_terms=cov.add_stochastic_terms,
            derivative_order=order, workspace_pool=pool)
    end
    # Retained covariance results remain private even when scratch is leased.
    model_dyn_cov     = copy(cov; workspace_pool=pool)

    ## 3 ── copy the process-noise model
    model_dyn_noise   = deepcopy(m.model_dyn_noise)

    ## 4 ── per-observation data (tuples) while preserving tuple element types
    model_obs = deepcopy(m.model_obs)
    model_obs_noise = deepcopy(m.model_obs_noise)

    ## 5 ── nodewise dynamics expansions
    D = copy(m.D)
    Dcache = copy(m.Dcache)

    ## 6 ── immutable scalars are reused
    is_impulsive = m.is_impulsive
    sig          = m.sig
    diffmethod   = m.diffmethod
    zn_cache     = _make_zn_cache(T, sig, Val(Nx), Val(Nu))

    ## 7 ── build the new struct (skip inner constructor on purpose)
    _DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}(
                                model_dyn_nominal,
                                model_dyn_cov,
                                model_dyn_noise,
                                model_obs,
                                model_obs_noise,
                                D,
                                Dcache,
                                is_impulsive,
                                sig,
                                diffmethod,
                                zn_cache; storage=m.storage)
end

# `deepcopy` of these maps, whether direct or reached through a wrapper's
# generic traversal, yields the same independent copy as `copy`, with an empty
# private workspace pool.
# Hooking `deepcopy_internal` keeps nested copies from traversing leased
# workspace pools, locks, and per-thread AD buffers.
for Map in (FullPlanningCovarianceUpdateMap, _DenseFullBeliefMap)
    @eval function Base.deepcopy_internal(m::$Map, stackdict::IdDict)
        haskey(stackdict, m) && return stackdict[m]
        result = copy(m)
        stackdict[m] = result
        return result
    end
end

function dynamics(model::CovariancePropagationDynamics, z::ComponentKnotPoint)
    z = _propagation_knotpoint(model, z)
    # unpack
    xn = state(z,Val(:nominal))
    Q = state(z,Val(:cov_noise))
    un = control(z,Val(:nominal))
    t = time(z)

    dx = dynamics(model.base, xn, un, t)
    f(x_) = dynamics(model.base, x_, un, t)
    A = ForwardDiff.jacobian(f, xn)
    F = evaluate(model.model_dyn_noise, xn, un)

    dQ = similar(Q)
    mul!(dQ, A, Q)      # dQ = A * Q
    tmp = similar(dQ)
    mul!(tmp, Q', A')   # tmp = Q' * A'
    dQ .+= tmp                           # dQ += tmp
    mul!(tmp, F, F')                     # tmp = F * F'
    dQ .+= tmp                           # dQ += tmp

    xdot = similar(state(z))
    xdot.nominal .= dx
    xdot.cov_noise .= dQ
    return xdot
end

# Every simultaneous observation sees the same prior error and process noise.
# Add their signal factors before taking outer products; only measurement-noise
# columns are independent. Keep the existing storage by placing the shared
# factor in the first available block and zeroing it in the remaining blocks.
# The same linear operation applies to first- and second-derivative tensors.
function _combine_observation_signals!(blocks, available, signal_columns)
    first_obs = 0
    for j in eachindex(available)
        available[j] || continue
        if first_obs == 0
            first_obs = j
        else
            shared = selectdim(blocks[first_obs], 2, 1:signal_columns)
            signal = selectdim(blocks[j], 2, 1:signal_columns)
            shared .+= signal
            fill!(signal, zero(eltype(signal)))
        end
    end
    return blocks
end

function discrete_dynamics!(model::FullPlanningCovarianceUpdateMap{T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}, xn, z::ComponentKnotPoint) where {T,HsT,RsT,Nx,Nu,Nw,Nobs,OS}
    # unpack
    copyto!(model.P_tilde_next[1], state(z,Val(:error_covariance))) # estimation error covariance
    copyto!(model.P_hat_next[1], state(z,Val(:estimated_state_covariance))) # estimated state covariance
    K = control(z,Val(:feedback_gain)) # feedback gain

    Ndt = length(model.obs_schedule.dts)
    for k in 1:Ndt
        dts_sqrt = sqrt(model.obs_schedule.dts[k]/2.0)
        @views mul!(model.G[k][:,1:Nw], model.Dn[k].fx, model.Fn[k].F)
        @views copyto!(model.G[k][:,Nw+1:end], model.Fn[k+1].F)
        model.G[k] .*= dts_sqrt
        fill!(model.U_bar_total[k], 0.0)

        for j in 1:Nobs
            @views copyto!(model.PXi[k][j][1:Nx,1:Nx], model.P_tilde_next[k])

            if !model.obs_schedule.obs_available[k,j]
                continue
            end
            idx = model.obs_schedule.obs_indices[k,j]

            copyto!(model.Wchol[j], model.Rs[j][idx].R)
            Wchol = cholesky!(Symmetric(model.Wchol[j]))

            ldiv!(model.WinvC[j], Wchol, model.Hs[j][idx].hx)
            mul!(model.CA[j], model.Hs[j][idx].hx, model.Dn[k].fx)
            mul!(model.WinvCA[j], model.WinvC[j], model.Dn[k].fx)

            @views mul!(model.U_bar[k][j], model.Hs[j][idx].hx', model.WinvC[j])
            transpose!(model.Mxx, model.U_bar[k][j])
            model.U_bar[k][j] .+= model.Mxx
            model.U_bar[k][j] ./= 2

            # total fisher information matrix
            model.U_bar_total[k] .+= model.U_bar[k][j]
            transpose!(model.Mxx, model.U_bar_total[k])
            model.U_bar_total[k] .+= model.Mxx
            model.U_bar_total[k] ./= 2

            # C
            @views copyto!(model.C[k][j][:,1:Nx], model.CA[j])
            @views mul!(model.C[k][j][:,Nx+1:Nx+Nw], model.CA[j], model.Fn[k].F, dts_sqrt, 0.0)
            @views mul!(model.C[k][j][:,Nx+Nw+1:Nx+2*Nw], model.Hs[j][idx].hx, model.Fn[k+1].F, dts_sqrt, 0.0)
            @views copyto!(model.C[k][j][:,Nx+2*Nw+1:end], Wchol.L)

            # Gamma = Hx * Winv * C * xi
            @views mul!(model.Gamma[k][j][:,1:Nx], model.Hs[j][idx].hx', model.WinvCA[j])
            @views ldiv!(model.WinvCG[j], Wchol, model.C[k][j][:,Nx+1:Nx+Nw])
            @views mul!(model.Gamma[k][j][:,Nx+1:Nx+Nw], model.Hs[j][idx].hx', model.WinvCG[j])
            @views ldiv!(model.WinvCG[j], Wchol, model.C[k][j][:,Nx+Nw+1:Nx+2*Nw])
            @views mul!(model.Gamma[k][j][:,Nx+Nw+1:Nx+2*Nw], model.Hs[j][idx].hx', model.WinvCG[j])
            @views mul!(model.Gamma[k][j][:,Nx+2*Nw+1:end], model.WinvC[j]', Wchol.L)
        end
        @views _combine_observation_signals!(model.Gamma[k], model.obs_schedule.obs_available[k,:], Nx+2*Nw)

        mul!(model.Mxx, model.Dn[k].fx, model.P_tilde_next[k])
        mul!(model.P_tilde_pre[k], model.Mxx, model.Dn[k].fx')
        mul!(model.P_tilde_pre[k], model.G[k], model.G[k]', 1.0, 1.0)
        to_psd!(model.P_tilde_pre[k], model.Mxx)

        copyto!(model.Mxx, model.P_tilde_pre[k])
        Mxx_chol = cholesky!(Symmetric(model.Mxx))
        ldiv!(model.Lambdapre[k], Mxx_chol, model.Inx)
        copyto!(model.Lambda[k], model.Lambdapre[k])
        model.Lambda[k] .+= model.U_bar_total[k]
        to_psd!(model.Lambda[k], model.Mxx)

        copyto!(model.Mxx, model.Lambda[k])
        Mxx_chol = cholesky!(Symmetric(model.Mxx))
        ldiv!(model.P_tilde_next[k+1], Mxx_chol, model.Inx)
        to_psd!(model.P_tilde_next[k+1], model.Mxx)

        # After an impulse f_u is zero (jacobian_computation!), so the
        # impulsive feedback acts once, at the impulse.
        copyto!(model.S[k], model.Dn[k].fx)
        mul!(model.S[k], model.Dn[k].fu, K, 1.0, 1.0)

        mul!(model.Mxx, model.S[k], model.P_hat_next[k])
        mul!(model.P_hat_next[k+1], model.Mxx, model.S[k]')
        for j = 1:length(model.Gamma[k])
            model.obs_schedule.obs_available[k,j] || continue
            mul!(model.P_tilde_nGamma[k][j], model.P_tilde_next[k+1], model.Gamma[k][j])
            mul!(model.Mxxi[j], model.P_tilde_nGamma[k][j], model.PXi[k][j])
            mul!(model.P_hat_next[k+1], model.Mxxi[j], model.P_tilde_nGamma[k][j]', 1.0, 1.0)
        end
        to_psd!(model.P_hat_next[k+1], model.Mxx)
    end

    # `xn === nothing` refreshes the propagation buffers only (derivative kernels).
    if xn !== nothing
        setstate!(xn, model.P_tilde_next[end], Val(:error_covariance))
        setstate!(xn, model.P_hat_next[end], Val(:estimated_state_covariance))
    end
end

function _full_planning_belief_dynamics!(model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, xn, z::ComponentKnotPoint) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
    S = eltype(state(z, Val(:nominal)))
    zn = if S === T
        model.zn_cache
    elseif model.sig isa StaticReturn
        z0 = SVector{Nx+Nu,S}(ntuple(_ -> zero(S), Nx + Nu))
        KnotPoint{Nx,Nu}(z0, time(z), timestep(z))
    else
        KnotPoint{Nx,Nu}(zeros(S, Nx), zeros(S, Nu), time(z), timestep(z))
    end

    settime!(zn, time(z))
    settimestep!(zn, timestep(z))
    setstate!(zn, state(z, Val(:nominal)))
    setcontrol!(zn, control(z, Val(:nominal)))

    jacobian_computation!(model,
                            zn,
                            jacobian!,
                            jacobian!,
                            jacobian!,
                            jacobian!,
                            bandle_stm!)

    # Propagate into the caller-owned output after nominal linearization.
    discrete_dynamics!(model.model_dyn_cov, xn, z)
    setstate!(xn, model.D.f, Val(:nominal))
    return xn
end

function discrete_dynamics(model::_DenseFullBeliefMap, z::ComponentKnotPoint)
    knot = _belief_knotpoint(model, z)
    return _full_planning_belief_dynamics!(model, similar(state(knot)), knot)
end

function discrete_dynamics!(model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}, xn, z::ComponentKnotPoint) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM}
    z = _belief_knotpoint(model, z)
    xn = _belief_output_storage(model, xn)
    if eltype(xn) !== eltype(state(z)) || _belief_output_aliases_input(xn, z)
        # Preserve the allocating interface's state precision before copying to
        # a differently typed destination, including its rounding behavior.
        copyto!(xn, _full_planning_belief_dynamics!(model, similar(state(z)), z))
    else
        _full_planning_belief_dynamics!(model, xn, z)
    end
    return xn
end

# The next belief is written into the state of `z2` in place for either
# signature: the returning form allocates the state and copies it (a static
# signature describes the nominal model, not the belief state, which is an
# array). The values are those of `setstate!(z2, discrete_dynamics(model, z1))`.
function propagate_dynamics!(::StaticReturn, model::_DenseFullBeliefMap, z2::AbstractKnotPoint, z1::AbstractKnotPoint)
    discrete_dynamics!(model, state(z2), z1)
    return nothing
end

# The expansions of the observations scheduled in substep k, the tuples of
# observation and noise models traversed by recursion so each call sees a
# concrete model.
@inline function _observation_expansions!(jacobian_func_obs!::FO, jacobian_func_obs_noise!::FN, model, k::Int, z,
        observations::Tuple, noises::Tuple, j::Int) where {FO,FN}
    if model.model_dyn_cov.obs_schedule.obs_available[k, j]
        idx = model.model_dyn_cov.obs_schedule.obs_indices[k, j]
        jacobian_func_obs!(model.sig, model.diffmethod, first(observations), model.model_dyn_cov.Hs[j][idx], z)
        jacobian_func_obs_noise!(model.sig, model.diffmethod, first(noises), model.model_dyn_cov.Rs[j][idx], z)
    end
    return _observation_expansions!(jacobian_func_obs!, jacobian_func_obs_noise!, model, k, z,
        Base.tail(observations), Base.tail(noises), j + 1)
end
@inline _observation_expansions!(jacobian_func_obs!, jacobian_func_obs_noise!, model, k::Int, z,
    ::Tuple{}, ::Tuple{}, j::Int) = nothing

@inline function jacobian_computation!(
    model::_DenseFullBeliefMap{T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM},
    z::KnotPoint,
    jacobian_func_dyn!::JF1,
    jacobian_func_dyn_noise!::JF2,
    jacobian_func_obs!::JF3,
    jacobian_func_obs_noise!::JF4,
    bandle_func!::BF,
) where {T,DD,DN,HsT,RsT,OT,ONT,OS,Nx,Nu,Nw,Nobs,Ndt,SIG,DM,JF1,JF2,JF3,JF4,BF}

    @assert isapprox(sum(model.model_dyn_cov.obs_schedule.dts), timestep(z))

    jacobian_func_dyn_noise!(model.sig, model.diffmethod, model.model_dyn_noise, model.model_dyn_cov.Fn[1], z)

    # divide (t, t+dt) into subnode
    t_curr = time(z)
    for k in 1:Ndt
        dt_sub = model.model_dyn_cov.obs_schedule.dts[k]

        # update timestep
        settimestep!(z, dt_sub)

        # compute STM for subnode
        jacobian_func_dyn!(model.sig, model.diffmethod, model.model_dyn_nominal, model.model_dyn_cov.Dn[k], z)
        # After the impulse (derivative_projection.jl) the substep has no input.
        model.is_impulsive && k > 1 && _drop_input_derivatives!(model.model_dyn_cov.Dn[k], Nx)
        setstate!(z, model.model_dyn_cov.Dn[k].f)

        # After an impulsive maneuver the remaining substeps have zero control input.
        if model.is_impulsive && k == 1
            setcontrol!(z, substep_control(model.model_dyn_nominal, control(z), false))
        end

        # time increment
        t_curr += dt_sub
        settime!(z, t_curr)

        # dynamical noise terms
        jacobian_func_dyn_noise!(model.sig, model.diffmethod, model.model_dyn_noise, model.model_dyn_cov.Fn[k+1], z)
        model.is_impulsive && _drop_input_derivatives!(model.model_dyn_cov.Fn[k+1], Nx)
        # One observation at a time (indexing a tuple of different observation
        # types at run time boxes it).
        _observation_expansions!(jacobian_func_obs!, jacobian_func_obs_noise!, model, k, z,
            model.model_obs, model.model_obs_noise, 1)
    end

    _bundle_belief_expansions!(bandle_func!, model.D, model.model_dyn_cov.Dn, model.Dcache, model.model_dyn_nominal, model.storage.persistent_inputs)

    return nothing
end

