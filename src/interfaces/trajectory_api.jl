
function _named_component(values, name::Symbol, category)
    if values isa ComponentArray
        hasproperty(values, name) || throw(ArgumentError("unknown $category component :$name; available: $(keys(values))"))
        return getproperty(values, name)
    end
    name === :nominal && return values
    throw(ArgumentError("unknown $category component :$name; this vector has only :nominal"))
end

state(z::AbstractKnotPoint, name::Symbol) = _named_component(state(z), name, :state)
control(z::AbstractKnotPoint, name::Symbol) = _named_component(control(z), name, :control)

"""
    states(trajectory, component::Symbol)
    controls(trajectory, component::Symbol)

Extract a named component at each valid knot, preserving its stored shape.
Use `error_covariance` or `estimated_state_covariance` to read the covariance
matrix components. Unknown components throw `ArgumentError`.
"""
states(Z::SampledTrajectory, name::Symbol) = [state(z, name) for z in Z]
controls(Z::SampledTrajectory, name::Symbol) = [control(Z[k], name) for k in eachcontrol(Z)]

function _covariance_matrix(x::ComponentArray, name::Symbol)
    hasproperty(x, name) || throw(ArgumentError("state has no :$name component"))
    value = getproperty(x, name)
    value isa AbstractMatrix || throw(ArgumentError(":$name must store a covariance matrix"))
    return value
end

"Covariance of the estimation error x - x̂, read from the `:error_covariance` matrix component."
error_covariance(x::ComponentArray) = _covariance_matrix(x, :error_covariance)
"Covariance of the estimated state x̂, read from the `:estimated_state_covariance` matrix component."
estimated_state_covariance(x::ComponentArray) = _covariance_matrix(x, :estimated_state_covariance)
"""
Covariance of the true state x about the nominal state: the sum of the
estimation-error covariance and the estimated-state covariance, since the
estimation error is orthogonal to the estimate.
"""
true_state_covariance(x::ComponentArray) = error_covariance(x) + estimated_state_covariance(x)

for f in (:error_covariance, :estimated_state_covariance, :true_state_covariance)
    @eval begin
        $f(z::AbstractKnotPoint) = $f(state(z))
        $f(Z::SampledTrajectory) = [$f(z) for z in Z]
    end
end

function _guess_entries(values, count; constant=false, label="initial guess")
    if constant && values isa AbstractVector{<:Real}
        return fill(values, count)
    elseif values isa AbstractMatrix
        size(values, 2) == count || throw(DimensionMismatch("$label requires $count columns"))
        return eachcol(values)
    elseif values isa AbstractVector
        length(values) == count || throw(DimensionMismatch("$label requires $count entries"))
        return values
    end
    throw(ArgumentError("$label must be a matrix or vector of vectors"))
end

function _guess_component_value(values, k, count, shape, name)
    values isa AbstractArray && size(values) == shape && eltype(values) <: Real && return values
    if length(shape) == 1 && values isa AbstractMatrix
        size(values) == (shape[1], count) || throw(DimensionMismatch("controls.$name has the wrong shape"))
        return view(values, :, k)
    elseif values isa AbstractVector && length(values) == count && size(values[k]) == shape
        return values[k]
    end
    throw(DimensionMismatch("controls.$name requires shape $shape or one such value per control knot"))
end

function _validated_guess_vector(destination, value, label)
    value isa AbstractVector && length(value) == length(destination) ||
        throw(DimensionMismatch("$label has the wrong dimension"))
    all(isfinite, value) || throw(ArgumentError("$label must be finite"))
    result = eltype(destination).(value)
    all(isfinite, result) || throw(ArgumentError("$label is not finite in the trajectory's element type"))
    return result
end

function _prepare_initial_guess(Z::SampledTrajectory; states=nothing, controls=nothing)
    X = states === nothing ? nothing : [
        _validated_guess_vector(state(Z[k]), value, "states[$k]")
        for (k, value) in enumerate(_guess_entries(states, length(Z); label="states"))]
    inds = eachcontrol(Z)
    U = if controls === nothing
        nothing
    elseif controls isa NamedTuple
        [begin
            current = control(Z[k])
            u = current isa ComponentArray ? copy(current) : Vector(current)
            for (name, values) in pairs(controls)
                destination = _named_component(u, name, :control)
                value = _guess_component_value(values, k, length(inds), size(destination), name)
                all(isfinite, value) || throw(ArgumentError("controls.$name must be finite"))
                destination .= value
            end
            all(isfinite, u) || throw(ArgumentError("controls[$k] must be finite"))
            u
        end for k in inds]
    else
        [_validated_guess_vector(control(Z[k]), value, "controls[$k]")
            for (k, value) in enumerate(_guess_entries(controls, length(inds); constant=true, label="controls"))]
    end
    return (; states=X, controls=U)
end

function _commit_initial_guess!(Z::SampledTrajectory, guess)
    guess.states === nothing || setstates!(Z, guess.states)
    guess.controls === nothing || setcontrols!(Z, guess.controls)
    return Z
end

"""
    set_initial_guess!(object; states=nothing, controls=nothing)

Replace initial guesses after validating all dimensions, names and finite values.
States accept a vector of vectors or a matrix with knots in columns. Controls
also accept a constant vector or a NamedTuple of constant/per-knot components.
Validation failure leaves the object unchanged. Terminal controls, when present,
are included. Omitted components retain their current values.
"""
function set_initial_guess!(Z::SampledTrajectory; states=nothing, controls=nothing)
    guess = _prepare_initial_guess(Z; states, controls)
    return _commit_initial_guess!(Z, guess)
end
