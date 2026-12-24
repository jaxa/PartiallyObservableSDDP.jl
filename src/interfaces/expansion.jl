# -------------------------------------
# Abstract Base
# -------------------------------------
abstract type AbstractExpansion{T} end

"""
    copyto!(dest::E, src::E)
Generic field-wise copy for any expansion subtype.
"""
function Base.copyto!(dest::E, src::E) where E<:AbstractExpansion
    @assert typeof(dest) === typeof(src)
    for field in fieldnames(E)
        x_dest = getproperty(dest, field)
        x_src  = getproperty(src, field)

        if x_dest isa SubArray
            continue

        elseif x_dest isa AbstractArray
            copyto!(x_dest, x_src)

        else
            setfield!(dest, field, x_src)
        end
    end
    return dest
end

"""
    copy(src::E) where E<:AbstractExpansion

Allocate a new instance of the same concrete expansion type as `src`,
then copy the *data* (not the view relationships) from `src` into it.
`SubArray` fields are left untouched because they already point into
the parent arrays that were just copied.
"""
function Base.copy(src::E) where E<:AbstractExpansion
    # 1. allocate a fresh, zero-initialized container of the same concrete type
    dest = (typeof(src))()      # relies on the zero-arg constructor each subtype defines

    # 2. copy the data with the generic field-wise `copyto!` above
    return copyto!(dest, src)   # returns `dest`
end

"""
    get_static(D::E, field::Symbol)
Extract array field as StaticArray (SVector or SMatrix) for any expansion subtype.
"""
function get_static(D::E, field::Symbol) where E<:AbstractExpansion
    arr = getproperty(D, field)
    sz = size(arr)
    T = eltype(arr)
    if length(sz) == 1
        return SVector{sz[1],T}(arr)
    elseif length(sz) == 2
        return SMatrix{sz[1],sz[2],T}(arr)
    else
        error("get_static: unsupported dimension $(length(sz)) for field $field")
    end
end

# -------------------------------------
# Dynamics Expansion
# -------------------------------------
mutable struct DynamicsExpansion{T,Nx,Nu} <: AbstractExpansion{T}
    f::Vector{T}
    jac_f::Matrix{T}
    hess_f::Array{T,3}
    fx::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    fu::SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
    fxx::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}
    fux::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}
    fuu::SubArray{T,3,Array{T,3},Tuple{UnitRange{Int},UnitRange{Int},UnitRange{Int}},false}

    function DynamicsExpansion{T,Nx,Nu}(; derivative_order::Int=2) where {T,Nx,Nu}
        derivative_order in (1, 2) || throw(ArgumentError("derivative_order must be 1 or 2"))
        f    = zeros(T, Nx)
        jac_f   = zeros(T, Nx+Nu, Nx+Nu)
        hess_f  = derivative_order == 2 ? zeros(T, Nx+Nu, Nx+Nu, Nx+Nu) : zeros(T, 0, 0, 0)
        fx   = @view jac_f[1:Nx,        1:Nx]
        fu   = @view jac_f[1:Nx, Nx+1:Nx+Nu]
        fxx  = derivative_order == 2 ? (@view hess_f[1:Nx,         1:Nx,         1:Nx]) : view(hess_f, 1:0, 1:0, 1:0)
        fux  = derivative_order == 2 ? (@view hess_f[1:Nx, Nx+1:Nx+Nu, 1:Nx]) : view(hess_f, 1:0, 1:0, 1:0)
        fuu  = derivative_order == 2 ? (@view hess_f[1:Nx, Nx+1:Nx+Nu, Nx+1:Nx+Nu]) : view(hess_f, 1:0, 1:0, 1:0)
        new(f, jac_f, hess_f, fx, fu, fxx, fux, fuu)
    end
end
DynamicsExpansion(::Type{T}, Nx::Integer, Nu::Integer; kwargs...) where T = DynamicsExpansion{T,Nx,Nu}(; kwargs...)
DynamicsExpansion{T}(Nx::Integer, Nu::Integer; kwargs...) where T = DynamicsExpansion(T,Nx,Nu; kwargs...)
DynamicsExpansion{T}(model::AbstractModel; kwargs...) where T =
    begin
        Nx,Nu = dims(model)
        DynamicsExpansion(T,Nx,Nu; kwargs...)
    end

# Preserve first-order storage when copying solver expansions.
function Base.copy(src::DynamicsExpansion{T,Nx,Nu}) where {T,Nx,Nu}
    dest = DynamicsExpansion{T,Nx,Nu}(derivative_order=isempty(src.hess_f) ? 1 : 2)
    return copyto!(dest, src)
end

function _require_derivative_storage(buffer::AbstractArray, order::Int)
    size(buffer, ndims(buffer)) > 0 || throw(ArgumentError(
        "Derivative order $order requires expansion storage constructed with derivative_order >= $order; rebuild the expansion."))
    return nothing
end

jacobian!(sig::FunctionSignature, diff::DiffMethod, model, D::DynamicsExpansion{T,Nx,Nu}, z::AbstractKnotPoint) where {T,Nx,Nu} =
    jacobian!(sig, diff, model, view(D.jac_f,1:Nx,1:Nx+Nu), D.f, z)
function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, model, D::DynamicsExpansion{T,Nx,Nu}, z::AbstractKnotPoint) where {T,Nx,Nu}
    _require_derivative_storage(D.hess_f, 2)
    jacobian_derivative!(sig, diff, model, view(D.hess_f,1:Nx,1:Nx+Nu,1:Nx+Nu), D.f, z)
end
function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, model, D::DynamicsExpansion{T,Nx,Nu}, z::AbstractKnotPoint) where {T,Nx,Nu}
    _require_derivative_storage(D.hess_f, 2)
    jacobian_and_derivative!(sig, diff, model, view(D.hess_f,1:Nx,1:Nx+Nu,1:Nx+Nu), view(D.jac_f,1:Nx,1:Nx+Nu), D.f, z)
end


# -------------------------------------
# Dynamics Noise Expansion
# -------------------------------------
mutable struct DynamicsNoiseExpansion{T,Nx,Nu,Nw} <: AbstractExpansion{T}
    F::Matrix{T}
    jac_F::Array{T,3}
    hess_F::Array{T,4}
    Fx::SubArray{T,3,Array{T,3},Tuple{ColonSlice,ColonSlice,UnitRange{Int}},true}
    Fu::SubArray{T,3,Array{T,3},Tuple{ColonSlice,ColonSlice,UnitRange{Int}},true}
    Fxx::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}
    Fux::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}
    Fuu::SubArray{T,4,Array{T,4},Tuple{ColonSlice,ColonSlice,UnitRange{Int},UnitRange{Int}},false}

    function DynamicsNoiseExpansion{T,Nx,Nu,Nw}(; derivative_order::Int=2) where {T,Nx,Nu,Nw}
        derivative_order in (1, 2) || throw(ArgumentError("derivative_order must be 1 or 2"))
        F    = zeros(T, Nx, Nw)
        jac_F   = zeros(T, Nx, Nw, Nx+Nu)
        hess_F  = derivative_order == 2 ? zeros(T, Nx, Nw, Nx+Nu, Nx+Nu) : zeros(T, 0, 0, 0, 0)
        Fx   = @view jac_F[:, :, 1:Nx]
        Fu   = @view jac_F[:, :, Nx+1:Nx+Nu]
        Fxx  = derivative_order == 2 ? (@view hess_F[:, :, 1:Nx,        1:Nx]) : view(hess_F, :, :, 1:0, 1:0)
        Fux  = derivative_order == 2 ? (@view hess_F[:, :, Nx+1:Nx+Nu, 1:Nx]) : view(hess_F, :, :, 1:0, 1:0)
        Fuu  = derivative_order == 2 ? (@view hess_F[:, :, Nx+1:Nx+Nu, Nx+1:Nx+Nu]) : view(hess_F, :, :, 1:0, 1:0)
        new(F, jac_F, hess_F, Fx, Fu, Fxx, Fux, Fuu)
    end
end
DynamicsNoiseExpansion(::Type{T}, Nx::Integer, Nu::Integer, Nw::Integer; kwargs...) where T = DynamicsNoiseExpansion{T,Nx,Nu,Nw}(; kwargs...)
DynamicsNoiseExpansion{T}(Nx::Integer, Nu::Integer, Nw::Integer; kwargs...) where T = DynamicsNoiseExpansion(T,Nx,Nu,Nw; kwargs...)
DynamicsNoiseExpansion{T}(model::AbstractProcessNoise; kwargs...) where T =
    begin
        Nx,Nu,Nw = dims(model)
        DynamicsNoiseExpansion{T}(Nx,Nu,Nw; kwargs...)
    end

function Base.copy(src::DynamicsNoiseExpansion{T,Nx,Nu,Nw}) where {T,Nx,Nu,Nw}
    dest = DynamicsNoiseExpansion{T,Nx,Nu,Nw}(; derivative_order=size(src.hess_F, 4) == 0 ? 1 : 2)
    return copyto!(dest, src)
end

jacobian!(sig::FunctionSignature, diff::DiffMethod, model, F::DynamicsNoiseExpansion, z::AbstractKnotPoint) = matrix_jacobian!(sig, diff, model, F.jac_F, F.F, z)
function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, model, F::DynamicsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(F.hess_F, 2)
    matrix_jacobian_derivative!(sig, diff, model, F.hess_F, F.F, z)
end
function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, model, F::DynamicsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(F.hess_F, 2)
    matrix_jacobian_and_derivative!(sig, diff, model, F.hess_F, F.jac_F, F.F, z)
end

# -------------------------------------
# Observation expansion
# -------------------------------------
mutable struct ObservationsExpansion{T,Ny,Nx} <: AbstractExpansion{T}
    h::Vector{T}
    hx::Matrix{T}
    hxx::Array{T,3}
    hxxx::Array{T,4}

    function ObservationsExpansion{T,Ny,Nx}(; derivative_order::Int=3) where {T,Ny,Nx}
        derivative_order in (1, 2, 3) || throw(ArgumentError("derivative_order must be 1, 2 or 3"))
        h   = zeros(T, Ny)
        hx  = zeros(T, Ny, Nx)
        hxx = derivative_order >= 2 ? zeros(T, Ny, Nx, Nx) : zeros(T, 0, 0, 0)
        hxxx = derivative_order == 3 ? zeros(T, Ny, Nx, Nx, Nx) : zeros(T, 0, 0, 0, 0)
        new(h, hx, hxx, hxxx)
    end
end
ObservationsExpansion(::Type{T}, Ny::Integer, Nx::Integer; kwargs...) where T = ObservationsExpansion{T,Ny,Nx}(; kwargs...)
ObservationsExpansion{T}(Ny::Integer, Nx::Integer; kwargs...) where T = ObservationsExpansion(T,Ny,Nx; kwargs...)
ObservationsExpansion{T}(model::AbstractObservation; kwargs...) where T =
    begin
        Nx,Ny = dims(model)
        ObservationsExpansion{T}(Ny,Nx; kwargs...)
    end
ObservationsExpansion{T}(models::Vector{<:AbstractObservation}; kwargs...) where T =
    begin
        Nx,Ny = dims(models)
        ObservationsExpansion{T}(Ny,Nx; kwargs...)
    end

function Base.copy(src::ObservationsExpansion{T,Ny,Nx}) where {T,Ny,Nx}
    order = size(src.hxxx, 4) > 0 ? 3 : size(src.hxx, 3) > 0 ? 2 : 1
    return copyto!(ObservationsExpansion{T,Ny,Nx}(; derivative_order=order), src)
end

jacobian!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservation, H::ObservationsExpansion, z::AbstractKnotPoint) = jacobian!(sig, diff, model, H.hx, H.h, z)
function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservation, H::ObservationsExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(H.hxx, 2)
    jacobian_derivative!(sig, diff, model, H.hxx, H.h, z)
end
function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservation, H::ObservationsExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(H.hxx, 2)
    jacobian_and_derivative!(sig, diff, model, H.hxx, H.hx, H.h, z)
end
function jacobian_3rd!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservation, H::ObservationsExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(H.hxxx, 3)
    jacobian_3rd!(sig, diff, model, H.hxxx, H.hxx, H.hx, H.h, z)
end

function jacobian!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservation}, H::ObservationsExpansion, z::AbstractKnotPoint)
    offset = 1
    for model in models
        ni = output_dim(model)
        subHx = view(H.hx, offset:offset+ni-1, :)
        subH = view(H.h, offset:offset+ni-1)
        jacobian!(sig, diff, model, subHx, subH, z)
        offset += ni
    end
    return nothing
end

function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservation}, H::ObservationsExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(H.hxx, 2)
    offset = 1
    for model in models
        ni = output_dim(model)
        subHxx = view(H.hxx, offset:offset+ni-1, :, :)
        subH = view(H.h, offset:offset+ni-1)
        jacobian_derivative!(sig, diff, model, subHxx, subH, z)
        offset += ni
    end
    return nothing
end

function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservation}, H::ObservationsExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(H.hxx, 2)
    offset = 1
    for model in models
        ni = output_dim(model)
        subHxx = view(H.hxx, offset:offset+ni-1, :, :)
        subHx = view(H.hx, offset:offset+ni-1, :)
        subH = view(H.h, offset:offset+ni-1)
        jacobian_and_derivative!(sig, diff, model, subHxx, subHx, subH, z)
        offset += ni
    end
    return nothing
end



# -------------------------------------
# Observation-noise expansion
# -------------------------------------
mutable struct ObservationsNoiseExpansion{T,Ny,Nx} <: AbstractExpansion{T}
    R::Matrix{T}
    Rx::Array{T,3}
    Rxx::Array{T,4}

    function ObservationsNoiseExpansion{T,Ny,Nx}(; derivative_order::Int=2) where {T,Ny,Nx}
        derivative_order in (1, 2) || throw(ArgumentError("derivative_order must be 1 or 2"))
        R   = zeros(T, Ny, Ny)
        Rx  = zeros(T, Ny, Ny, Nx)
        Rxx = derivative_order == 2 ? zeros(T, Ny, Ny, Nx, Nx) : zeros(T, 0, 0, 0, 0)
        new(R, Rx, Rxx)
    end
end
ObservationsNoiseExpansion(::Type{T}, Ny::Integer, Nx::Integer; kwargs...) where T = ObservationsNoiseExpansion{T,Ny,Nx}(; kwargs...)
ObservationsNoiseExpansion{T}(Ny::Integer, Nx::Integer; kwargs...) where T = ObservationsNoiseExpansion(T,Ny,Nx; kwargs...)
ObservationsNoiseExpansion{T}(model::AbstractObservationNoise; kwargs...) where T =
    begin
        Nx, Ny = dims(model)
        ObservationsNoiseExpansion{T}(Ny,Nx; kwargs...)
    end
ObservationsNoiseExpansion{T}(models::Vector{<:AbstractObservationNoise}; kwargs...) where T =
    begin
        Nx, Ny = dims(models)
        ObservationsNoiseExpansion{T}(Ny,Nx; kwargs...)
    end

function Base.copy(src::ObservationsNoiseExpansion{T,Ny,Nx}) where {T,Ny,Nx}
    dest = ObservationsNoiseExpansion{T,Ny,Nx}(; derivative_order=size(src.Rxx, 4) == 0 ? 1 : 2)
    return copyto!(dest, src)
end

jacobian!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservationNoise, R::ObservationsNoiseExpansion, z::AbstractKnotPoint) = matrix_jacobian!(sig, diff, model, R.Rx, R.R, z)
function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservationNoise, R::ObservationsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(R.Rxx, 2)
    matrix_jacobian_derivative!(sig, diff, model, R.Rxx, R.R, z)
end
function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, model::AbstractObservationNoise, R::ObservationsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(R.Rxx, 2)
    matrix_jacobian_and_derivative!(sig, diff, model, R.Rxx, R.Rx, R.R, z)
end

function jacobian!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservationNoise}, R::ObservationsNoiseExpansion, z::AbstractKnotPoint)
    offset = 1
    for model in models
        ni = output_dim(model)
        subRx = view(R.Rx, offset:offset+ni-1, offset:offset+ni-1, :)
        subR = view(R.R, offset:offset+ni-1, offset:offset+ni-1)
        matrix_jacobian!(sig, diff, model, subRx, subR, z)
        offset += ni
    end
    return nothing
end

function jacobian_derivative!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservationNoise}, R::ObservationsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(R.Rxx, 2)
    offset = 1
    for model in models
        ni = output_dim(model)
        subRxx = view(R.Rxx, offset:offset+ni-1, offset:offset+ni-1, :, :)
        subR = view(R.R, offset:offset+ni-1, offset:offset+ni-1)
        matrix_jacobian_derivative!(sig, diff, model, subRxx, subR, z)
        offset += ni
    end
    return nothing
end

function jacobian_and_derivative!(sig::FunctionSignature, diff::DiffMethod, models::Vector{<:AbstractObservationNoise}, R::ObservationsNoiseExpansion, z::AbstractKnotPoint)
    _require_derivative_storage(R.Rxx, 2)
    offset = 1
    for model in models
        ni = output_dim(model)
        subRxx = view(R.Rxx, offset:offset+ni-1, offset:offset+ni-1, :, :)
        subRx = view(R.Rx, offset:offset+ni-1, offset:offset+ni-1, :)
        subR = view(R.R, offset:offset+ni-1, offset:offset+ni-1)
        matrix_jacobian_and_derivative!(sig, diff, model, subRxx, subRx, subR, z)
        offset += ni
    end
    return nothing
end

function bandle_stm!(D::DynamicsExpansion{T,Nx,Nu},
    Ds::Vector{<:DynamicsExpansion},
    Dcache::DynamicsExpansion{T,Nx,Nu},
    is_continuous::Bool=true) where {T,Nx,Nu}
    copyto!(D.jac_f, Ds[1].jac_f)

    if is_continuous
        for i in 1:Nu
            D.jac_f[Nx+i, Nx+i] = 1.0
        end
    end

    copyto!(Dcache.jac_f, D.jac_f)
    for k in 1:length(Ds)-1
        if is_continuous
            for i in 1:Nu
                Ds[k+1].jac_f[Nx+i, Nx+i] = 1.0
            end
        end

        mul!(D.jac_f, Ds[k+1].jac_f, Dcache.jac_f)
        copyto!(Dcache.jac_f, D.jac_f)
    end

    copyto!(D.f, Ds[end].f)
end

function bandle_expansion!(D::DynamicsExpansion{T,Nx,Nu},
                            Ds::Vector{<:DynamicsExpansion},
                            Dcache::DynamicsExpansion{T,Nx,Nu},
                            is_continuous::Bool=true) where {T,Nx,Nu}
    copyto!(D.jac_f, Ds[1].jac_f)
    copyto!(D.hess_f, Ds[1].hess_f)

    if is_continuous
        for i in 1:Nu
            D.jac_f[Nx+i, Nx+i] = 1.0
        end
    end

    copyto!(Dcache.jac_f, D.jac_f)
    copyto!(Dcache.hess_f, D.hess_f)
    for k in 1:length(Ds)-1
        if is_continuous
            for i in 1:Nu
                Ds[k+1].jac_f[Nx+i, Nx+i] = 1.0
            end
        end

        mul!(D.jac_f, Ds[k+1].jac_f, Dcache.jac_f)

        contract_set_23_21!(Val(:123), D.hess_f, Ds[k+1].jac_f, Dcache.hess_f)
        contract_set_32_21!(Val(:132), Dcache.hess_f, Ds[k+1].hess_f, Dcache.jac_f)
        contract_add_32_31!(Val(:123), D.hess_f, Dcache.hess_f, Dcache.jac_f)

        copyto!(Dcache.jac_f, D.jac_f)
        copyto!(Dcache.hess_f, D.hess_f)
    end

    copyto!(D.f, Ds[end].f)
end


function tensor_multiplication!(C, A, B, order::Int)
    Ctmp = tensor_multiplication(A, B, order)
    for i in eachindex(C)
        copyto!(C[i], Ctmp[i])
    end
end

