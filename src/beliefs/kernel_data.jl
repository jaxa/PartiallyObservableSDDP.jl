# Dimension-free views of the full-covariance update maps and knot points for their
# derivative kernels.
#
# The full-covariance derivative chain (jacobian_err_cov!, jacobian_est_cov!,
# their second-order counterparts, replace! and chainrule!) would otherwise take
# the update map and the component knot point. Both carry the state, input,
# noise and observation dimensions in their types, so every new configuration
# would recompile the whole chain. The views below carry the same arrays under
# types that depend only on the element type `T`.
#
# The view is built at each derivative evaluation: it only collects references
# (and the small observation tuples into vectors), so it is always consistent
# with the arrays currently held by the update map.

"Fields of `FullPlanningCovarianceUpdateMap` read by the derivative kernels."
struct _FullCovKernelData{T}
    Dn::Vector{_ExpansionBlocks{T}}
    Fn::Vector{_NoiseExpansionBlocks{T}}
    Hs::Vector{Vector{ObservationsExpansion{T}}}
    Rs::Vector{Vector{ObservationsNoiseExpansion{T}}}
    obs_schedule::_ScheduleView{T}
    is_impulsive::Bool
    ny::Vector{Int}
    U_bar::Vector{Vector{Matrix{T}}}
    Gamma::Vector{Vector{Matrix{T}}}
    PXi::Vector{Vector{Matrix{T}}}
    G::Vector{Matrix{T}}
    P_tilde_pre::Vector{Matrix{T}}
    Lambdapre::Vector{Matrix{T}}
    P_tilde_next::Vector{Matrix{T}}
    # Planning maps only (empty for the estimation map).
    P_tilde_nGamma::Vector{Vector{Matrix{T}}}
    S::Vector{Matrix{T}}
    P_hat_next::Vector{Matrix{T}}
    Inx::Diagonal{T,Vector{T}}
    # Planning maps also propagate the estimated state covariance.
    planning::Bool
end

_observation_vectors(tuples) = [collect(t) for t in tuples]

function _FullCovKernelData(cov)
    T = eltype(cov.Inx)
    planning = cov isa FullPlanningCovarianceUpdateMap
    return _FullCovKernelData{T}(
        _ExpansionBlocks.(cov.Dn), _NoiseExpansionBlocks.(cov.Fn),
        Vector{ObservationsExpansion{T}}[h for h in cov.Hs],
        Vector{ObservationsNoiseExpansion{T}}[r for r in cov.Rs],
        _ScheduleView(cov.obs_schedule), cov.is_impulsive, cov.ny,
        _observation_vectors(cov.U_bar), _observation_vectors(cov.Gamma), _observation_vectors(cov.PXi),
        cov.G, cov.P_tilde_pre, cov.Lambdapre, cov.P_tilde_next,
        planning ? _observation_vectors(cov.P_tilde_nGamma) : Vector{Matrix{T}}[],
        planning ? cov.S : Matrix{T}[], planning ? cov.P_hat_next : Matrix{T}[],
        cov.Inx, planning)
end

# The same views, refilled into `views` (`_FullCovKernelViews`, held by the
# borrowed derivative cache) instead of new vectors.
function _FullCovKernelData(cov, views::_FullCovKernelViews{T}) where {T}
    planning = cov isa FullPlanningCovarianceUpdateMap
    return _FullCovKernelData{T}(
        _refill_views!(views.Dn, cov.Dn, _ExpansionBlocks), _refill_views!(views.Fn, cov.Fn, _NoiseExpansionBlocks),
        _refill_views!(views.Hs, cov.Hs, identity), _refill_views!(views.Rs, cov.Rs, identity),
        _refill_schedule_view!(views, cov.obs_schedule), cov.is_impulsive, cov.ny,
        _refill_observation_vectors!(views.U_bar, cov.U_bar), _refill_observation_vectors!(views.Gamma, cov.Gamma),
        _refill_observation_vectors!(views.PXi, cov.PXi),
        cov.G, cov.P_tilde_pre, cov.Lambdapre, cov.P_tilde_next,
        planning ? _refill_observation_vectors!(views.P_tilde_nGamma, cov.P_tilde_nGamma) : Vector{Matrix{T}}[],
        planning ? cov.S : Matrix{T}[], planning ? cov.P_hat_next : Matrix{T}[],
        cov.Inx, planning)
end

function _refill_views!(destination::Vector, source, view::F) where {F}
    length(destination) == length(source) || resize!(destination, length(source))
    @inbounds for k in eachindex(source)
        destination[k] = view(source[k])
    end
    return destination
end

# The tuples of `source` (one per substep) as vectors.
function _refill_observation_vectors!(destination::Vector{Vector{M}}, source) where {M}
    length(destination) == length(source) || resize!(destination, length(source))
    for k in eachindex(source)
        isassigned(destination, k) || (destination[k] = M[])
        entries, tuple = destination[k], source[k]
        length(entries) == length(tuple) || resize!(entries, length(tuple))
        for j in eachindex(tuple)
            entries[j] = tuple[j]
        end
    end
    return destination
end

function _refill_schedule_view!(views::_FullCovKernelViews, schedule)
    length(views.dts) == length(schedule.dts) || resize!(views.dts, length(schedule.dts))
    size(views.obs_available) == size(schedule.obs_available) ||
        (views.obs_available = Matrix{Bool}(undef, size(schedule.obs_available)))
    size(views.obs_indices) == size(schedule.obs_indices) ||
        (views.obs_indices = Matrix{Int}(undef, size(schedule.obs_indices)))
    return _ScheduleView(copyto!(views.dts, schedule.dts), copyto!(views.obs_available, schedule.obs_available),
        copyto!(views.obs_indices, schedule.obs_indices))
end

"Component ranges and feedback gain of a belief knot point."
struct _BeliefKnotIndex{T}
    nx_all::Int
    x_nominal::UnitRange{Int}
    x_err_cov::UnitRange{Int}
    x_est_cov::UnitRange{Int}
    u_nominal::UnitRange{Int}
    u_gain::UnitRange{Int}
    K::Matrix{T}
end

# `feedback_gain=false` for maps without the gain input (estimation).
function _BeliefKnotIndex(cov, z::ComponentKnotPoint; feedback_gain::Bool=true)
    T = eltype(cov.Inx)
    D = first(cov.Dn)
    K = feedback_gain ? copyto!(Matrix{T}(undef, size(D.fu, 2), size(D.fx, 1)), control(z, Val(:feedback_gain))) :
        Matrix{T}(undef, 0, 0)
    return _BeliefKnotIndex{T}(length(state(z)),
        getstateindex(z, Val(:nominal)), getstateindex(z, Val(:error_covariance)),
        getstateindex(z, Val(:estimated_state_covariance)),
        getcontrolindex(z, Val(:nominal)), getcontrolindex(z, Val(:feedback_gain)), K)
end

# The same with the gain copied into `views`.
function _BeliefKnotIndex(cov, z::ComponentKnotPoint, views::_FullCovKernelViews{T}) where {T}
    D = first(cov.Dn)
    size(views.K) == (size(D.fu, 2), size(D.fx, 1)) || (views.K = Matrix{T}(undef, size(D.fu, 2), size(D.fx, 1)))
    K = copyto!(views.K, control(z, Val(:feedback_gain)))
    return _BeliefKnotIndex{T}(length(state(z)),
        getstateindex(z, Val(:nominal)), getstateindex(z, Val(:error_covariance)),
        getstateindex(z, Val(:estimated_state_covariance)),
        getcontrolindex(z, Val(:nominal)), getcontrolindex(z, Val(:feedback_gain)), K)
end
