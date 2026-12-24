_ordinary_component_buffer(::AbstractArray) = false
_ordinary_component_buffer(::Vector{<:Number}) = true
_ordinary_component_buffer(values::SubArray) = _ordinary_component_buffer(parent(values))

function _component_knotpoint_vectype(x, u, use_static)
    # For ordinary backing vectors with overlapping names, ComponentArrays'
    # concatenation always returns a plain Vector. Derive that exact type
    # without allocating the concatenation just to inspect its type.
    if _ordinary_component_buffer(ComponentArrays.getdata(x)) &&
            _ordinary_component_buffer(ComponentArrays.getdata(u)) &&
            any(key -> key in keys(x), keys(u))
        T = promote_type(eltype(x), eltype(u))
        return use_static ? SizedArray{Tuple{length(x) + length(u)},T,1,1,Vector{T}} : Vector{T}
    end
    # Disjoint component names and static/custom backing arrays have their own
    # concatenation rules. Preserve the public vectype convention for them.
    values = vcat(x, u)
    return use_static ? typeof(SizedVector{length(x) + length(u)}(values)) : typeof(values)
end

"""
    ComponentKnotPoint{Nx,Nu,Vx,Vu,T} <: AbstractKnotPoint{Nx,Nu,Vector{T},T}

A mutable `AbstractKnotPoint` implementation that stores state and control separately as ComponentArrays.
This allows for accessing specific components of the state and control vectors using keywords.

# Constructors

    ComponentKnotPoint{Nx,Nu}(x::Vx, u::Vu, t, dt)
    ComponentKnotPoint(x::ComponentArray, u::ComponentArray, t, dt)

# Example

```julia
x = ComponentArray(nominal=[1.0, 2.0], error_covariance=[0.1, 0.0, 0.0, 0.1])
u = ComponentArray(nominal=[0.0])
z = ComponentKnotPoint(x, u, 0.0, 0.1)

state(z)                 # the full state
state(z, :nominal)       # one named component
control(z, :nominal)
setstate!(z, 2 .* x)     # overwrite the full state
```
"""
mutable struct ComponentKnotPoint{Nx,Nu,V,T,Tx<:ComponentArray,Tu<:ComponentArray} <: AbstractKnotPoint{Nx,Nu,V,T}
    x::Tx               # State ComponentArray - typed
    u::Tu               # Control ComponentArray - typed
    t::T                # Time
    dt::T               # Time step
    n::Int              # State dimension
    m::Int              # Control dimension

    # Main constructor
    function ComponentKnotPoint(x::Tx, u::Tu, t::T, dt::T; use_static::Bool=false) where {Tx<:ComponentArray,Tu<:ComponentArray,T}
        Nx = length(x)
        Nu = length(u)
        @assert Nx > 0

        V = _component_knotpoint_vectype(x, u, use_static)
        return new{Nx,Nu,V,T,Tx,Tu}(x, u, t, dt, Nx, Nu)
    end

    # Dimensions taken from the type parameters (e.g. of a template knot), so
    # the knot type is inferable where the lengths are known only at run time.
    function ComponentKnotPoint{Nx,Nu}(x::Tx, u::Tu, t::T, dt::T; use_static::Bool=false) where {Nx,Nu,Tx<:ComponentArray,Tu<:ComponentArray,T}
        length(x) == Nx && length(u) == Nu ||
            throw(DimensionMismatch("component vectors do not match the knot point dimensions"))
        @assert Nx > 0
        V = _component_knotpoint_vectype(x, u, use_static)
        return new{Nx,Nu,V,T,Tx,Tu}(x, u, t, dt, Nx, Nu)
    end

    function ComponentKnotPoint(x::AbstractArray, u::AbstractArray, t, dt; use_static::Bool=false)
        # Convert to ComponentArrays
        x_ca = x isa ComponentArray ? x : ComponentArray(nominal=x)
        u_ca = u isa ComponentArray ? u : ComponentArray(nominal=u)

        # Time and timestep share one field type. Promote only these scalars,
        # including their AD partials, while preserving state/control storage.
        promoted_time, promoted_step = promote(t, dt)
        return ComponentKnotPoint(x_ca, u_ca, promoted_time, promoted_step; use_static)
    end
end

# Interface methods
state_dim(z::ComponentKnotPoint{Nx}) where Nx = Nx
control_dim(z::ComponentKnotPoint{<:Any,Nu}) where Nu = Nu
vectype(::Type{<:ComponentKnotPoint{<:Any,<:Any,V}}) where V = V
@inline getparams(z::ComponentKnotPoint) = (t=z.t, dt=z.dt)
@inline getdata(z::ComponentKnotPoint) = vcat(z.x, z.u)

@inline getstate(z::ComponentKnotPoint) = z.x
@inline state(z::ComponentKnotPoint) = getstate(z)
@inline getcontrol(z::ComponentKnotPoint) = z.u
@inline control(z::ComponentKnotPoint) = getcontrol(z)

@inline getstate(z::ComponentKnotPoint, v::AbstractVector) =
    ComponentArray(view(v, 1:state_dim(z)), ComponentArrays.getaxes(z.x))
@inline getcontrol(z::ComponentKnotPoint, v::AbstractVector) =
    ComponentArray(view(v, state_dim(z)+1:state_dim(z)+control_dim(z)), ComponentArrays.getaxes(z.u))

function StaticKnotPoint(z::ComponentKnotPoint, v::AbstractVector)
    use_static = vectype(z) <: StaticArray
    return ComponentKnotPoint(getstate(z, v), getcontrol(z, v), time(z), timestep(z); use_static)
end

@inline function _component_unitrange(values::ComponentArray, key::Symbol)
    # ComponentArray axes already encode the ranges. Looking them up directly
    # avoids formatting every scalar's label and rebuilding a dictionary.
    indices = ComponentArrays.indexmap(first(ComponentArrays.getaxes(values)))
    haskey(indices, key) || return 1:0
    selected = ComponentArrays.viewindex(getproperty(indices, key))
    selected isa Integer && return Int(selected):Int(selected)
    isempty(selected) && return 1:0
    selected isa AbstractUnitRange && return Int(first(selected)):Int(last(selected))
    range = to_unitrange(selected)
    range === nothing && throw(ArgumentError("component :$key must use contiguous indices"))
    return range
end

# The shape of component `key` from the axis type of a ComponentArray, as
# `Val(shape)`, or `nothing` when the axis does not record it. The static
# accessors below build an SVector or SMatrix of that shape, so their return
# type is inferred and the calls do not allocate (a size read from the
# component view at run time is not inferable).
@generated function _static_component_shape(::Type{CA}, ::Val{key}) where {CA<:ComponentArray,key}
    axes = ComponentArrays.getaxes(CA)
    length(axes) == 1 || return nothing
    index = ComponentArrays.indexmap(axes[1])
    index isa NamedTuple && haskey(index, key) || return nothing
    component = getfield(index, key)
    hasfield(typeof(component), :ax) || return nothing
    shape = component.ax
    shape isa Union{ComponentArrays.ShapedAxis,ComponentArrays.Shaped1DAxis} || return nothing
    return Val(size(shape))
end

@inline _static_component(v, ::Val{S}) where {S} = length(S) == 1 ? SVector{S[1]}(v) : SMatrix{S[1],S[2]}(v)
@inline function _static_component(v, ::Nothing)
    sv = size(v)
    return length(sv) == 1 ? SVector{sv[1]}(v) : SMatrix{sv[1],sv[2]}(v)
end

# Component names with generated accessors such as `state(z, Val(:nominal))`.
const COMPONENT_KEYS = (:nominal, :error_covariance, :estimated_state_covariance, :feedback_gain, :cov_noise)

for key in COMPONENT_KEYS
    # Literal property lookups retain inferred, allocation-free kernel access.
    state_key = control_key = QuoteNode(key)
    state_value = control_value = :(getproperty(values, $(QuoteNode(key))))
    @eval begin
        @inline _state_component_key(values::ComponentArray, ::Val{$(QuoteNode(key))}) = $state_key
        @inline _control_component_key(values::ComponentArray, ::Val{$(QuoteNode(key))}) = $control_key
        @inline _state_component(values::ComponentArray, ::Val{$(QuoteNode(key))}) = $state_value
        @inline _control_component(values::ComponentArray, ::Val{$(QuoteNode(key))}) = $control_value
        @inline getstate(z::ComponentKnotPoint, ::Val{$(QuoteNode(key))}) =
            _state_component(getstate(z), Val($(QuoteNode(key))))
        @inline state(z::ComponentKnotPoint, ::Val{$(QuoteNode(key))}) = getstate(z, Val($(QuoteNode(key))))

        @inline function getstate(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V <: StaticArray}
            s = getstate(z)
            v = _state_component(s, Val($(QuoteNode(key))))
            return _static_component(v, _static_component_shape(typeof(s), Val($(QuoteNode(key)))))
        end
        @inline state(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V <: StaticArray} = getstate(z, Val($(QuoteNode(key))))

        @inline getcontrol(z::ComponentKnotPoint, ::Val{$(QuoteNode(key))}) =
            _control_component(getcontrol(z), Val($(QuoteNode(key))))
        @inline control(z::ComponentKnotPoint, ::Val{$(QuoteNode(key))}) = getcontrol(z, Val($(QuoteNode(key))))

        @inline function getcontrol(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V <: StaticArray}
            c = getcontrol(z)
            v = _control_component(c, Val($(QuoteNode(key))))
            return _static_component(v, _static_component_shape(typeof(c), Val($(QuoteNode(key)))))
        end
        @inline control(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V <: StaticArray} = getcontrol(z, Val($(QuoteNode(key))))

        @inline setstate!(z::ComponentKnotPoint, x, ::Val{$(QuoteNode(key))}) =
            getproperty(getstate(z), _state_component_key(getstate(z), Val($(QuoteNode(key))))) .= x
        @inline setcontrol!(z::ComponentKnotPoint, u, ::Val{$(QuoteNode(key))}) =
            getproperty(getcontrol(z), _control_component_key(getcontrol(z), Val($(QuoteNode(key))))) .= u

        @inline state(x::Tx, ::Val{$(QuoteNode(key))}) where Tx<:ComponentArray = begin
            _state_component(x, Val($(QuoteNode(key))))
        end
        @inline control(u::Tu, ::Val{$(QuoteNode(key))}) where Tu<:ComponentArray = begin
            _control_component(u, Val($(QuoteNode(key))))
        end
        @inline setstate!(x::Tx, v, ::Val{$(QuoteNode(key))}) where Tx<:ComponentArray =
            getproperty(x, _state_component_key(x, Val($(QuoteNode(key))))) .= v
        @inline setcontrol!(u::Tu, v, ::Val{$(QuoteNode(key))}) where Tu<:ComponentArray =
            getproperty(u, _control_component_key(u, Val($(QuoteNode(key))))) .= v

        @inline getstateindex(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V} =
            _component_unitrange(getstate(z), _state_component_key(getstate(z), Val($(QuoteNode(key)))))
        @inline getcontrolindex(z::ComponentKnotPoint{Nx,Nu,V}, ::Val{$(QuoteNode(key))}) where {Nx,Nu,V} =
            _component_unitrange(getcontrol(z), _control_component_key(getcontrol(z), Val($(QuoteNode(key)))))
    end
end

@inline getstateindex(z::ComponentKnotPoint, ::Val{key}) where {key} =
    _component_unitrange(getstate(z), key)
@inline getcontrolindex(z::ComponentKnotPoint, ::Val{key}) where {key} =
    _component_unitrange(getcontrol(z), key)

