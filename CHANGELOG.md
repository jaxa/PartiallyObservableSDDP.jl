# Changelog

## 0.2.0

The public release. It updates the implementation used for the paper's
results (0.1.0). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) describes how these
changes affect the results.

### Fixed

- With the default `StaticReturn` signature, a process-noise or
  observation-noise model that defined only the returning `evaluate` failed
  with a `NotImplementedError`: the derivatives took the package's fallback
  `evaluate!` for one the model defined. They now use `evaluate!` only when the
  model defines it.
- `PO.true_state_covariance` had no method for a belief state. It now returns
  the sum of the error covariance and the estimated-state covariance.
- The examples' trajectory and control figures drew the nominal control plus
  its chance margin with the largest eigenvalue of K P Kᵀ instead of its trace,
  which `PO.StochasticControlNorm` constrains; the line was up to about 1 %
  below the constrained value.

### Added

- `examples/quickstart.jl`, a small problem that solves in about a second.
- The third derivatives of the nominal dynamics and of the observation
  functions in the second-order expansions, formed with nested
  single-direction dual numbers (one evaluation per unordered index triple).
  `PO.THIRD_ORDER_EXPANSION[]` switches them on and off; they are on by
  default.

### Changed

- The Monte Carlo evaluation draws every random number, including the
  measurement noise, from the generator passed to `PO.run_monte_carlo`, so a
  fixed seed reproduces the trials. The measurement noise was drawn from
  Julia's global generator before.
- The solver iterations allocate nothing once a solver has run its first
  iteration (with one thread; `Threads.@threads` allocates its tasks),
  including the third derivatives and dynamics integrated by OrdinaryDiffEq
  (`test/allocation_test.jl`): the belief expansions, the derivatives of the
  noise models, the cost and constraint evaluations, the cached ODE
  integrators and the augmented Lagrangian loop reuse workspaces, and calls
  through abstractly typed fields do not box their arguments.
- The examples' Gates execution-error models form their identity matrix as a
  static matrix for static controls, so evaluating them allocates nothing.
- The examples run the Monte Carlo evaluation only after a solve that ends with
  `SOLVE_SUCCEEDED`; `allow_unconverged=true` evaluates the policy of another
  solve, with a warning.

### Unchanged

- The first-order expansions and the problem definitions.

## 0.1.0

The implementation used for the paper's results. It omitted the third
derivatives of the nominal dynamics and of the observation functions, as the
paper states.
