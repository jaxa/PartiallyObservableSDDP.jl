
############################################################################################
#                              OBJECTIVES                                                  #
############################################################################################

abstract type AbstractObjective end

"""
    Objective{C}

Objective: stores stage cost(s) and terminal cost functions. All the cost functions
at each time step must have the same type.

Constructors:

    Objective(cost, cost_term, N)
    Objective(costs::Vector{<:CostFunction})
"""
struct Objective{C} <: AbstractObjective
    cost::Vector{C}
    J::Vector{Float64}
    const_grad::BitVector
    const_hess::BitVector
    diffmethod::Vector{DiffMethod}
    function Objective(cost::Vector{C};
                       diffmethod=default_diffmethod.(cost)
    ) where C <: CostFunction
        N = length(cost)
        J = zeros(N)
        grad = zeros(Bool,N)
        hess = zeros(Bool,N)
        if diffmethod isa DiffMethod
            diffmethod = fill(diffmethod, N)
        end
        new{C}(cost, J, grad, hess, diffmethod)
    end
end

# Constructors

function Objective(cost::CostFunction, cost_terminal::CostFunction, N::Int; kwargs...)
    Objective([k < N ? deepcopy(cost) : cost_terminal for k = 1:N]; kwargs...)
end

"""
	cost(obj::Objective, Z::SampledTrajectory)

Evaluate the cost for a trajectory.
"""
function cost(obj::Objective, Z::SampledTrajectory{<:Any,<:Any,<:AbstractFloat})
    cost!(obj, Z)
    J = get_J(obj)
    return sum(J)
end

@inline function cost!(obj::Objective, Z::SampledTrajectory)
    @inbounds for k in eachindex(obj.J)
        z  = Z[k]
        obj.J[k] = evaluate(obj.cost[k], z)
    end
    return nothing
end

# Methods
"Get the vector of costs at each knot point. `sum(get_J(obj))` is equal to the cost"
get_J(obj::Objective) = obj.J

# Iteration and indexing
@inline Base.firstindex(obj::Objective) = firstindex(obj.cost)
@inline Base.length(obj::Objective) = length(obj.cost)

Base.show(io::IO, obj::Objective{C}) where C = print(io,"Objective")

