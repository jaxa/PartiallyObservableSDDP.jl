# Light-dark domain: a planar double integrator observed by a position sensor
# whose noise grows with the distance to a landmark.

PO.@autodiff struct LightDark <: PO.AbstractContinuousDynamics end

PO.@autodiff struct LightDarkNoise{T} <: PO.AbstractProcessNoise
    σ1::T
    σ2::T
    σ3::T
    σ4::T
    ε::T
    function LightDarkNoise(σ1, σ2, σ3, σ4, ε)
        T = eltype(σ1)
        new{T}(σ1, σ2, σ3, σ4, ε)
    end
end

PO.@autodiff struct Pos <: PO.AbstractObservation end

PO.@autodiff struct PosNoise{T} <: PO.AbstractObservationNoise
    noise_base::T
    noise_dist::T
    landmark_pos::Vector{T}
    function PosNoise(noise_base, noise_dist, landmark_pos)
        T = eltype(noise_base)
        new{T}(noise_base, noise_dist, landmark_pos)
    end
end

function PO.dynamics(model::LightDark, x, u, t)
    return @SVector [x[3], x[4], u[1], u[2]]
end

function PO.dynamics!(model::LightDark, xdot, x, u, t)
    xdot[1] = x[3]
    xdot[2] = x[4]
    xdot[3] = u[1]
    xdot[4] = u[2]
    return nothing
end

function PO.impulsive_dynamics(model::LightDark, x, u, t)
    return @SVector [x[1], x[2], x[3] + u[1], x[4] + u[2]]
end

function PO.impulsive_dynamics!(model::LightDark, xi, x, u, t)
    xi .= x
    xi[3:4] .+= u
    return nothing
end

function PO.evaluate(model::LightDarkNoise, x, u)
    return @SMatrix [model.σ1 0 0 0;
                     0 model.σ1 0 0;
                     0 0 model.σ2 0;
                     0 0 0 model.σ2]
end

function PO.evaluate!(model::LightDarkNoise, F, x, u)
    copyto!(F, PO.evaluate(model, x, u))
    return nothing
end

PO.evaluate(model::Pos, x, t) = @SVector [x[1], x[2]]

function PO.evaluate!(model::Pos, y, x, t)
    y[1] = x[1]
    y[2] = x[2]
    return nothing
end

function PO.evaluate(model::PosNoise, x, t)
    r = norm(x[1:2] - model.landmark_pos)
    σ2 = model.noise_base^2 + r^2 * model.noise_dist^2
    return @SMatrix [σ2 0; 0 σ2]
end

function PO.evaluate!(model::PosNoise, R, x, t)
    copyto!(R, PO.evaluate(model, x, t))
    return nothing
end

PO.state_dim(::LightDark) = 4
PO.control_dim(::LightDark) = 2
PO.state_dim(::LightDarkNoise) = 4
PO.control_dim(::LightDarkNoise) = 2
PO.output_dim(::LightDarkNoise) = 4
PO.state_dim(::Pos) = 4
PO.output_dim(::Pos) = 2
PO.state_dim(::PosNoise) = 4
PO.output_dim(::PosNoise) = 2
