struct ALObjective{T,O<:AbstractObjective} <: AbstractALObjective{T}
    obj::O
    conset::ALConstraintSet{T}
    alcost::Vector{T}
    function ALObjective{T}(obj::AbstractObjective) where T
        new{T,typeof(obj)}(
            obj,
            ALConstraintSet{T}(),
            zeros(T, length(obj)),
        )
    end
end
