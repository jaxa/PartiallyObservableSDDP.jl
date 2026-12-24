struct StaticObservationSchedule{T, N, M, MAT<:SMatrix{N,M,Bool}, IDX<:SMatrix{N,M,Int}}
    dts           ::SVector{N, T}          # sub‑step lengths
    obs_available ::MAT    # measurement yes/no
    obs_indices   ::IDX     # running counters     (0 ⇒ unused)
    function StaticObservationSchedule(dts::SVector{N,T}, obs_available::SMatrix{N,M,Bool}, obs_indices::SMatrix{N,M,Int}) where {N,M,T}
        new{T,N,M,typeof(obs_available),typeof(obs_indices)}(dts, obs_available, obs_indices)
    end
    function StaticObservationSchedule(dts::SVector{N,T}, obs_available::SMatrix{N,M,Bool}) where {N,M,T}
        idx = _make_indices(obs_available)
        new{T,N,M,typeof(obs_available),typeof(idx)}(dts, obs_available, idx)
    end
end

@inline _as_svector(v::AbstractVector{T}) where {T} = SVector{length(v),T}(Tuple(v))

@inline function _as_smatrix_bool(obs_available::AbstractMatrix{Bool})
    N, M = size(obs_available)
    return SMatrix{N,M,Bool}(obs_available)
end

function StaticObservationSchedule(dts::AbstractVector{T}, obs_available::AbstractMatrix{Bool}) where {T}
    length(dts) == size(obs_available, 1) || throw(ArgumentError("length(dts) must match size(obs_available, 1)"))
    return StaticObservationSchedule(_as_svector(dts), _as_smatrix_bool(obs_available))
end

@inline function _make_indices(obs_av::SMatrix{N,M,Bool}) where {N,M}
    idx_mut = MMatrix{N,M,Int}(zeros(Int, N, M))
    colcnt  = MVector{M,Int}(zeros(Int, M))
    @inbounds for k in 1:N
        for j in 1:M
            if obs_av[k,j]
                colcnt[j] += 1
                idx_mut[k,j] = colcnt[j]
            else
                idx_mut[k,j] = 0
            end
        end
    end
    return SMatrix{N,M,Int}(idx_mut)
end

function count_obs(schedule::StaticObservationSchedule)
    obsA = schedule.obs_available
    M = size(obsA, 2)
    [ count(x -> x == true, obsA[:, j]) for j in 1:M ]
end

