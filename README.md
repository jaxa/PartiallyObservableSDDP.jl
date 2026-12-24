# PartiallyObservableSDDP.jl

<p align="center">
  <img src="docs/assets/logo.svg" alt="PartiallyObservableSDDP.jl logo" width="200">
</p>

A Julia package for constrained belief-space trajectory optimization of
nonlinear stochastic systems under partial observability.

The package jointly optimizes nominal trajectories and feedback policies using
stochastic differential dynamic programming, accounting for state estimation
uncertainty, state- and control-dependent process noise, and chance
constraints.

Applications include autonomous spacecraft guidance, robotic motion planning,
active sensing, and stochastic optimal control. The examples cover an
Earth-to-Mars transfer, a transfer in the circular restricted three-body
problem, and the light-dark problem, a benchmark for planning with active
sensing.

<p align="center">
  <img src="docs/assets/light_dark_overview.png" width="760"
       alt="Light-dark problem: the optimized trajectory detours toward the landmark, where the position measurements are accurate, before it reaches the target; the position uncertainty predicted by the solver matches 500 closed-loop Monte Carlo trials">
</p>

In the light-dark problem (`examples/light_dark.jl`), a planar double
integrator starts from an uncertain position and must reach the target with
minimum fuel and a small terminal covariance. Its position sensor is accurate
only near the landmark (the light bands in (a)), so the optimized trajectory
first heads toward the landmark, as close as the chance constraint y ≤ 3
allows, and the estimation error shrinks there. The feedback policy then uses
the improved estimate to remove the deviation left by the uncertain start. The
3σ ellipses in (a) and the curves in (b) compare the uncertainty predicted by
the solver with 500 closed-loop Monte Carlo trials, which run with an extended
Kalman filter in the loop.

**Key features**

- Nonlinear continuous-time dynamics and impulsive control
- Joint optimization of nominal controls and feedback gains
- State- and control-dependent uncertainty models
- Second-order expansions of the belief dynamics
- Chance-constrained trajectory optimization with an augmented Lagrangian solver
- Automatic differentiation, with the derivatives computed in parallel over the knot points
- Closed-loop Monte Carlo simulation with an extended Kalman filter in the loop

This is the companion code for the paper

> Stochastic Differential Dynamic Programming for Trajectory Optimization Under Partial Observability,
> *Journal of Guidance, Control, and Dynamics*, in press,
> [doi:10.2514/1.G010208](https://doi.org/10.2514/1.G010208)
> (preprint: [arXiv:2605.07529](https://arxiv.org/abs/2605.07529))

The package implements PO-SDDP, the paper's method. The belief carries the
nominal state, the estimation-error covariance and the estimated-state
covariance; observations update it through an extended Kalman filter.

SDDP in the package name stands for stochastic differential dynamic
programming. The package is unrelated to [SDDP.jl](https://github.com/odow/SDDP.jl),
which implements stochastic dual dynamic programming for multistage stochastic
programs.

## Getting started

Julia 1.12 or later is required. The package has been tested on x86_64
Linux (WSL2, Intel Core Ultra 9 285K; Julia 1.13.1 and 1.13.4), Windows
(Intel Core i9-14900KF; Julia 1.13.1) and macOS (Apple M2; Julia 1.13.4): the
default tests pass and every case of the paper solves on all three. The
reference values were recorded on the Linux machine; the other machines
reach nearby local solutions (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

```bash
git clone https://github.com/jaxa/PartiallyObservableSDDP.jl
cd PartiallyObservableSDDP.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using PartiallyObservableSDDP'
```

The commands here and below run from the root of the repository.

The examples have their own environment (it adds the plotting and
interpolation packages). Its `Manifest.toml`, resolved with Julia 1.13.1, pins
the package versions the reference values were recorded with:

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
```

Epochs are TDB seconds past J2000 (`PO.EphemerisEpoch(et)`). The Earth-to-Mars
example gives its departure date as that number, converted once from UTC with
SPICE, so no SPICE kernel is needed to run it.

## Quick start

`examples/quickstart.jl` solves a small light-dark problem: a planar double
integrator moves from the origin to (4, 0) in 4 s (8 knot points) while a
position sensor, whose noise grows with the distance to a landmark at (5, 5),
measures it once per control interval. The solver optimizes the nominal control
and the feedback gain under a chance constraint on the control norm, and a
100-trial closed-loop Monte Carlo evaluation runs the policy with an EKF in the
loop. The script defines the four models, the problem, the solve and the Monte
Carlo evaluation in turn, and needs only the package's own dependencies:

```bash
julia --project=. examples/quickstart.jl
```

It prints

```text
status:          SOLVE_SUCCEEDED
iterations:      127
objective:       2.6561926077260187
max violation:   1.6835062372969271e-9
terminal state:  [4.0, -0.0, -0.0, 0.0]
Monte Carlo:     100/100 trials completed without numerical errors
RMS terminal estimation error: 0.06067603887494603
```

The Monte Carlo count is of trials that ran to the end, not of trials that met
the constraints, and the RMS error is that of the terminal estimate,
`x_true - x_est`, not the distance to the target. The script evaluates the
policy only if the solve ends with `SOLVE_SUCCEEDED`; the example scripts stop
the same way unless they are called with `allow_unconverged=true`.

The iteration count and the last digits can differ on another machine (see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md)). The solve itself takes about a
second. The first run in a Julia session also compiles the derivatives of the
new model types, which takes one to two minutes; solving again in the same
session (for example from the REPL with `include("examples/quickstart.jl")`,
then changing the problem) is fast.

## Examples

Each example builds the problem, solves it, runs a 500-trial closed-loop Monte
Carlo evaluation, as in the paper, and saves figures under
`results/<scenario>/`, among them the overview figures on this page. Set
`POSDDP_EXAMPLE_FIGURES=0` to skip the figures. The solvers expand the
dynamics and the cost at the knot points in parallel, so start Julia with
several threads (`-t auto`) for faster solves.

```bash
julia -t auto --project=examples examples/light_dark.jl
julia -t auto --project=examples examples/earth_mars_transfer.jl 3   # execution-error level 1 | 2 | 3 (Gates shutoff error σ_sh = 1 %, 8 %, 13 %)
julia -t auto --project=examples examples/crtbp.jl 1                 # covariance weight 1 | 2 (Qk = 10, 500)
```

| Example | Problem | Time with `-t auto` on a 24-thread desktop |
|---|---|---|
| `light_dark.jl` | Planar double integrator with a position sensor whose noise grows with the distance to a landmark | about 1.5 min |
| `earth_mars_transfer.jl` | Low-thrust Earth-to-Mars transfer with a state- and control-dependent execution error, observed from the Earth | 2.5–3.5 min per case |
| `crtbp.jl` | Transfer in the circular restricted three-body problem, observed by range and range rate from the Earth | about 30 min (Qk = 10), 15 min (Qk = 500) |

<p align="center">
  <img src="docs/assets/earth_mars_overview.png" width="820"
       alt="Earth-to-Mars transfer: the trajectory and its thrust directions, the thrust acceleration with its chance margin, and the position uncertainty predicted by the solver and from 500 Monte Carlo trials">
</p>

The Earth-to-Mars transfer with the largest execution error
(`earth_mars_transfer.jl 3`): (a) the transfer in the ecliptic plane, with the
thrust direction; (b) the thrust acceleration, whose nominal value plus the
chance margin stays within the limit; (c) the position uncertainty, predicted
by the solver and from 500 closed-loop Monte Carlo trials, which ends within
the terminal covariance bound. The deviation from the nominal agrees with the
prediction, but the estimation error of the trials is larger than predicted
through most of the transfer, by a factor of up to about 2.5 after day 140.

<p align="center">
  <img src="docs/assets/crtbp_overview.png" width="820"
       alt="CRTBP transfer from an L2 halo orbit to an L1 halo orbit: the trajectory with its thrusting and coasting arcs, the thrust acceleration with its chance margin, and the position uncertainty predicted by the solver and from 500 Monte Carlo trials">
</p>

The transfer from an L2 halo orbit to an L1 halo orbit in the Earth-Moon
circular restricted three-body problem (`crtbp.jl 1`), with the same panels;
(a) shows the transfer in the rotating frame (in Earth-Moon distances), with
its thrusting and coasting arcs.

## Defining your own models

A problem uses four models. Each is a struct marked with `PO.@autodiff`, which
generates the first- and second-order derivatives (and the third derivatives
used in the second-order belief expansions) with ForwardDiff, so no Jacobian is
written by hand.

| Model | Supertype | Method to define | Dimensions to define |
|---|---|---|---|
| Dynamics ẋ = f(x, u, t) | `PO.AbstractContinuousDynamics` | `PO.dynamics(model, x, u, t)` returns ẋ | `state_dim`, `control_dim` |
| Process noise | `PO.AbstractProcessNoise` | `PO.evaluate(model, x, u)` returns F (n × w); F Fᵀ is the noise intensity in the covariance dynamics | `state_dim`, `control_dim`, `output_dim` (= w) |
| Observation y = h(x, t) | `PO.AbstractObservation` | `PO.evaluate(model, x, t)` returns y | `state_dim`, `output_dim` |
| Observation noise | `PO.AbstractObservationNoise` | `PO.evaluate(model, x, t)` returns the covariance R | `state_dim`, `output_dim` |

For example, the light-dark dynamics are

```julia
using PartiallyObservableSDDP, StaticArrays
const PO = PartiallyObservableSDDP

PO.@autodiff struct LightDark <: PO.AbstractContinuousDynamics end
PO.dynamics(::LightDark, x, u, t) = @SVector [x[3], x[4], u[1], u[2]]
PO.state_dim(::LightDark) = 4
PO.control_dim(::LightDark) = 2
```

Model parameters are fields of the struct. `@autodiff` adds fields and type
parameters for the derivative caches, so a parametric struct needs an inner
constructor written as a `function` block that calls `new{T}` with the fields
you declared:

```julia
PO.@autodiff struct LandmarkNoise{T} <: PO.AbstractObservationNoise
    base::T
    slope::T
    landmark::SVector{2,T}
    function LandmarkNoise(base, slope, landmark)
        T = typeof(base)
        new{T}(base, slope, SVector{2,T}(landmark))
    end
end
```

The noise may depend on the state and the control, as the Gates
execution-error model in `examples/models/earth_mars_transfer.jl` does.

- The methods in the table return their result (`SVector`/`SMatrix` is
  best); this is the default signature, `sig=PO.StaticReturn()`. With
  `sig=PO.InPlace()`, also define the in-place forms
  `PO.dynamics!(model, ẋ, x, u, t)` and `PO.evaluate!(model, out, x, u)` /
  `PO.evaluate!(model, out, x, t)`.
- Impulsive maneuvers (`maneuvertype=PO.IMPULSIVE`) also need
  `PO.impulsive_dynamics(model, x, u, t)`, which returns the state just after
  the impulse. The impulse, and with it the feedback correction, is applied
  once at the start of each knot interval; the dynamics then see a zero input.

`examples/models/light_dark.jl` is the smallest complete set of four models
(its observation noise grows with the distance to a landmark).
`examples/models/crtbp.jl` observes range and range rate from the Earth, fixed
in the rotating frame, and `examples/models/earth_mars_transfer.jl` from the
Earth moving on its orbit (a time-dependent observation model).

## Defining a problem

A problem is declared from the dynamics and the three other models:

```julia
using PartiallyObservableSDDP
const PO = PartiallyObservableSDDP

plan = PO.ObservationPlan([PO.ObservationSource(:sensor, obs_model, obs_noise;
    times=[1.0], basis=:stage_normalized)])            # one measurement per interval
E = PO.EpochManager(; tspan=(0.0, 10.0), intervals=49, observation_plan=plan)

cost = PO.StochasticMinimumFuelCost(; smoothing=1e-8, gain_weight=2.0)
prob = PO.Problem(dynamics; epoch=E,
    initial_state=(nominal=x0, error_covariance=Σ0, estimated_state_covariance=P0),
    process_noise=noise_model,
    objective=(stage=cost, terminal=cost),
    constraints=[PO.StochasticControlNorm(Tmax; probability=0.999) => :stages,
                 PO.GoalConstraint(xf) => :terminal => PO.ConstraintOptions(penalty_max=1e40)],
    integration=PO.RK4(dynamics),
    initial_guess=(controls=(nominal=zeros(m), feedback_gain=zeros(m, n)),))

solver = PO.ALSolver(prob)        # options: PO.ALSolverOptions(; iterations, verbose, ...)
PO.solve!(solver)
sol = PO.solution_summary(solver) # nominal_states, nominal_controls, feedback_gains, covariances, status, ...
sol.status == PO.SOLVE_SUCCEEDED ||
    error("Solver convergence was not confirmed: $(sol.status)")

guidance = PO.LTVFeedbackGuidance(sol.nominal_controls, sol.feedback_gains, sol.nominal_states)
mc_config = PO.MonteCarloConfig(n_trials=100, process_noise_covariance=:nonlinear_covariance_ode)
mc = PO.run_monte_carlo(prob, guidance, mc_config)   # an EKF in the loop
```

`PO.EpochManager` sets the time span and the number of knot intervals.
`PO.ObservationPlan` lists the sensors as `PO.ObservationSource`s, each with its
observation model, its noise model and the measurement times within each
interval. The costs and constraints are

| Name | Use |
|---|---|
| `PO.StochasticMinimumFuelCost` | Fuel of the nominal control, with penalties on the feedback gain and the covariances |
| `PO.StochasticControlNorm` | Chance constraint on the control norm, including the feedback correction |
| `PO.LinearStateChanceConstraint` | Chance constraint on a linear function of the state |
| `PO.GoalConstraint` | Terminal constraint on the nominal state |
| `PO.LogSchattenMaxApprox` | Smooth approximation of a terminal bound on the true-state covariance (estimated-state covariance + estimation-error covariance) |

- Costs and constraints are built without the state and control dimensions;
  `Problem` fills them in from the dynamics.
- `constraint => target => options` attaches augmented-Lagrangian settings to
  one constraint: a `PO.ConstraintOptions` replaces the solver's
  `constraint_defaults`, and a NamedTuple such as `(penalty_max=1e40,)` changes
  only the fields it names. Constraints without options use
  `constraint_defaults`.
- The solver defaults (`PO.ALSolverOptions`) are the settings used for the
  paper's examples, including the analytic expansions of the belief dynamics.
  `PO.DDPSolver` solves problems without constraints.
- The Monte Carlo evaluation draws the process noise with the covariance of the
  nonlinear covariance ODE along the true state (this is also the default of
  `PO.MonteCarloConfig`; see its docstring for the other settings). Every
  random number, including the measurement noise, comes from the generator
  passed to `PO.run_monte_carlo` (`rng`), so a fixed seed reproduces the trials.

The exported names, and the model methods, accessors and time units used
qualified (`PO.dynamics`, `PO.states`, ...), have docstrings; read them in the
REPL with `?`, for example `?PO.ALSolverOptions` for the solver options.

## Tests

```bash
JULIA_NUM_THREADS=auto julia --project=. -e 'using Pkg; Pkg.test()'
```

`JULIA_NUM_THREADS` (rather than `-t`) passes the thread count on to the test
process that `Pkg.test` starts.

The default run solves small problems for the feature combinations (in-place
and static signatures, impulsive maneuvers, first- and second-order expansions,
both solvers, an adaptive integrator, Monte Carlo reproducibility for a fixed
seed), checks that they converge to the goal and that the signatures and
integrators agree, checks the first- and second-order belief expansions
against finite differences of the belief map (continuous and impulsive, with
one and several observation substeps, with and without the third-order terms),
runs the quick start, and compares the light-dark example with the values in
`test/reference/`. Set `POSDDP_FULL_REFERENCE=1` to compare every case in the
paper (the three Earth-to-Mars noise levels and both CRTBP weights as well).
With one thread (`JULIA_NUM_THREADS=1`) it also checks that the solver
iterations allocate nothing once a solver has run; with more threads that check
is skipped, because `Threads.@threads` allocates its tasks.

The results depend on the machine, the optimization level and the package
versions (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)), so the reference
comparison does not compare digits: it checks that each case converges with
every constraint satisfied, to an objective and a nominal ΔV close to the
recorded ones (within 3 % and 5 %), and that the trials of a short Monte Carlo
evaluation run to the end without numerical errors. To run every comparison
with the package versions the reference values were recorded with:

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
POSDDP_FULL_REFERENCE=1 julia -t auto --project=examples test/runtests.jl
```

## Reproducibility

The optimization problems are sensitive to floating-point rounding: the
operating system, the CPU, the optimization level and the package versions can
lead the solver to a nearby local solution with a different iteration count.
The values in `test/reference/` are the solutions on one machine, recorded with
the versions pinned in `examples/Manifest.toml`; to record them again:

```bash
julia -t auto --project=examples test/record_reference.jl [CASE ...]
```

This package updates the implementation used for the paper: the second-order
expansions include the third derivatives of the nominal dynamics and the
observation functions, which the paper's implementation omitted, so rerunning
the examples does not reproduce the paper's tables to the digit.
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) describes the differences from the
paper's implementation, the effect of the third-order terms, the dependence on
the environment, the quantitative comparison with the paper, and a known
limitation of the execution-error model;
[CHANGELOG.md](CHANGELOG.md) lists the changes.

## Repository layout

```text
src/
  PartiallyObservableSDDP.jl   module entry and exports
  kernels/      generated dense tensor contraction kernels
  interfaces/   knot points, function interfaces, automatic differentiation, layouts
  dynamics/     integrated and composed discrete maps, integrators, time chart
  beliefs/      full-covariance belief dynamics and their expansions
  problem/      time, epochs, observation plans, costs, constraints, problem definition
  solvers/      DDP and augmented Lagrangian solvers
  simulation/   estimators, guidance policies, Monte Carlo evaluation
examples/       the quick start, the paper's scenarios and their model definitions
docs/           the logo (drawn by docs/make_logo.jl) and the overview figures
test/           feature tests and reference comparisons
```

## Citation

If you use this package, please cite the paper (the metadata is also in
[`CITATION.cff`](CITATION.cff)):

```bibtex
@article{fujiwara2026stochastic,
  title   = {Stochastic Differential Dynamic Programming for Trajectory Optimization Under Partial Observability},
  author  = {Fujiwara, Masahiro and Ozaki, Naoya},
  journal = {Journal of Guidance, Control, and Dynamics},
  year    = {2026},
  note    = {in press},
  doi     = {10.2514/1.G010208},
  url     = {https://doi.org/10.2514/1.G010208}
}
```

## License

Original work in this repository is Copyright (c) 2026 Japan Aerospace
Exploration Agency and is distributed under the [MIT License](LICENSE).
This repository also includes code derived from Altro.jl, RobotDynamics.jl,
and TrajectoryOptimization.jl. Their original MIT license notices are retained
in [`licenses/`](licenses/) and documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
