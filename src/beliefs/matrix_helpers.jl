# Small helpers shared by the belief map and its derivative kernels.

"`DynamicsExpansion` fields without the state/input dimension type parameters."
struct _ExpansionBlocks{T}
    f::Vector{T}
    jac_f::Matrix{T}
    hess_f::Array{T,3}
    fx::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    fu::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    fxx::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}
    fux::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}
    fuu::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}
end
_ExpansionBlocks(D::DynamicsExpansion{T}) where {T} =
    _ExpansionBlocks{T}(D.f, D.jac_f, D.hess_f, D.fx, D.fu, D.fxx, D.fux, D.fuu)

"`DynamicsNoiseExpansion` fields without the dimension type parameters."
struct _NoiseExpansionBlocks{T}
    F::Matrix{T}
    jac_F::Array{T,3}
    hess_F::Array{T,4}
    Fx::SubArray{T,3,Array{T,3},Tuple{ColonSlice,ColonSlice,UnitRange{Int}},true}
    Fu::SubArray{T,3,Array{T,3},Tuple{ColonSlice,ColonSlice,UnitRange{Int}},true}
    Fxx::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}
    Fux::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}
    Fuu::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}
end
_NoiseExpansionBlocks(F::DynamicsNoiseExpansion{T}) where {T} =
    _NoiseExpansionBlocks{T}(F.F, F.jac_F, F.hess_F, F.Fx, F.Fu, F.Fxx, F.Fux, F.Fuu)

"`StaticObservationSchedule` with ordinary arrays instead of sized static arrays."
struct _ScheduleView{T}
    dts::Vector{T}
    obs_available::Matrix{Bool}
    obs_indices::Matrix{Int}
end
_ScheduleView(schedule) = _ScheduleView(collect(schedule.dts), Matrix{Bool}(schedule.obs_available),
    Matrix{Int}(schedule.obs_indices))

@inline function _is_diagonal_matrix(A::AbstractMatrix{T}, n::Int=size(A, 1)) where {T}
    size(A, 1) == n && size(A, 2) == n || return false
    @inbounds for j in 1:n, i in 1:n
        if i != j && A[i, j] != zero(T)
            return false
        end
    end
    return true
end

"""
    _chol_tangent_from_symmetric!(dL, L, dS)

Directional derivative `dL` of the lower Cholesky factor `L` of a symmetric
matrix `S` for the symmetric perturbation `dS`, from `dS = dL L' + L dL'`.
"""
@inline function _chol_tangent_from_symmetric!(dL::AbstractMatrix{T}, L::AbstractMatrix{T}, dS::AbstractMatrix{T}) where {T}
    n = size(L, 1)
    @inbounds for j in 1:n
        s = zero(T)
        for k in 1:j-1
            s += dL[j, k] * L[j, k]
        end
        dLjj = (dS[j, j] - 2 * s) / (2 * L[j, j])
        dL[j, j] = dLjj
        for i in j+1:n
            t = zero(T)
            for k in 1:j-1
                t += dL[i, k] * L[j, k] + L[i, k] * dL[j, k]
            end
            dL[i, j] = (dS[i, j] - t - dLjj * L[i, j]) / L[j, j]
        end
        for i in 1:j-1
            dL[i, j] = zero(T)
        end
    end
    return dL
end

"Symmetric tangent `dL L' + L dL'` of `L L'`."
@inline function _obs_covariance_tangent!(Y, L, dL)
    mul!(Y, dL, L')
    mul!(Y, L, dL', one(eltype(Y)), one(eltype(Y)))
    return Y
end

# The full covariance propagation accepts correlated observation noise; its
# derivatives use the same inverse and lower Cholesky factor of R.
function _full_observation_noise_factors!(Winv, L, R)
    n = size(R, 1)
    fill!(Winv, 0)
    if _is_diagonal_matrix(R, n)
        fill!(L, 0)
        for i in 1:n
            Winv[i, i] = inv(R[i, i])
            L[i, i] = sqrt(R[i, i])
        end
    else
        copyto!(L, R)
        F = cholesky!(Symmetric(L, :L))
        for i in 1:n
            Winv[i, i] = 1
        end
        ldiv!(F, Winv)
        tril!(L)
    end
    return nothing
end
