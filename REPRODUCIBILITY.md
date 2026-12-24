# Reproducibility

This file describes how the results of this package relate to the reference
values in `test/reference/` and to the paper's results, and what they depend
on.

## Dependence on the environment

The optimization problems are sensitive to floating-point rounding. Anything
that changes the last digits of intermediate results can make the solver take
a different path to a nearby local solution, with a different iteration
count: the operating system and the CPU, the instruction set the code is
compiled for, the optimization level (Julia's default `-O2` vectorizes and
fuses operations differently from `-O1`), the Julia and package versions, and
changes to the implementation that are exact only in exact arithmetic.

The light-dark example, for instance, has converged in 636 to 723 iterations
on different machines, instruction sets and optimization levels, with
objectives that agree to eight digits. The longer Earth-to-Mars and CRTBP
cases can reach different local solutions, with objectives that have differed
by up to 1.5 %.

With the same compiled code on the same machine, the results do not depend on
the number of threads.

## Reference values

The values in `test/reference/`, one file per case in the paper, were recorded
from the example scripts by `test/record_reference.jl`, which also records the
Julia version, the platform (operating system and CPU), the optimization
level, the date and the solver statistics:

```bash
julia -t auto --project=examples test/record_reference.jl [CASE ...]
```

They were recorded with Julia 1.13.4 at `-O1` and the package versions pinned
in `examples/Manifest.toml` on x86_64 Linux (WSL2, Intel Core Ultra 9 285K).
To use those versions:

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
```

The values are the solutions on that machine, not values to reproduce to the
digit, so the tests (`test/reference_test.jl`) check that each case converges
to a solution of its problem close to them:

- the solver converges (`SOLVE_SUCCEEDED`), and every constraint, including
  the terminal state and, in the light-dark and Earth-to-Mars cases, the
  terminal covariance bound, holds within the solver's constraint tolerance;
- the objective agrees within 3 % and the nominal ΔV within 5 %;
- every trial of a three-trial closed-loop Monte Carlo evaluation runs to the end
  without numerical errors.

The iteration counts, the terminal covariances and the feedback gains are
recorded but not compared.

## Differences from the paper's implementation

This package is an update of the implementation used for the paper's results.
That implementation omitted the third derivatives of the nominal dynamics and
of the observation functions, as the paper states. Here they are included, and
the second-order expansions match finite differences of the belief map
(`test/belief_expansion_test.jl`). [CHANGELOG.md](CHANGELOG.md) lists the
changes. The first-order expansions and the problem definitions are unchanged.

The changes only affect the quadratic model of the backward pass, so the solver
can converge to a different local solution of the same problem, and rerunning
the examples does not reproduce the paper's tables to the digit.

The comparison methods in the paper (belief-space iLQG, SCP and the
deterministic DDP solution) are not part of this package.

## With and without the third-order terms

The third derivatives are on by default (`PO.THIRD_ORDER_EXPANSION[]`).
Setting `PO.THIRD_ORDER_EXPANSION[] = false` drops them and makes a solver
iteration of the Earth-to-Mars and CRTBP examples two to three times faster
(measured with one thread and 10 and 12 knot points), but from the zero initial
guess the CRTBP case with
Qk = 500 then converges to a much worse local solution (a nominal ΔV about
60 % larger).

## Quantitative comparison with the paper

The comparisons in this section are for the solutions in `test/reference/`,
evaluated with 500 Monte Carlo trials as in the paper. Other machines can
reach nearby local solutions with slightly different values.

**Nominal solutions.** In the five cases with a nominal ΔV in the paper, it
agrees within about 0.4 %, except for the Earth-to-Mars case with shutoff
error σ_sh = 13 %, where the solver reaches a different local solution with a
1.7 % lower nominal ΔV. The iteration counts and the terminal covariance
metrics differ.

**Closed-loop Monte Carlo.** All trials run to the end. The 99th-percentile ΔV
agrees with the paper within about 1.6 % in five cases (4 % lower for the
Earth-to-Mars case with σ_sh = 13 %, the different local solution above). In the
light-dark and Earth-to-Mars cases, the normalized Schatten-8 measure of the
sample terminal covariance is 0.89 to 1.03 against a predicted 0.99 to 1.00
(the sample variances of 500 trials have a relative standard error of about
6 %).

The Monte Carlo evaluation draws every random number, including the
measurement noise, from the generator passed to `PO.run_monte_carlo`, so a
fixed seed reproduces the trials of a given solution. The examples run 500
trials, as the paper did (`n_mc` in `run_light_dark`, `run_earth_mars_transfer`
and `run_crtbp`); the reference values and the tests use three. The code used
for the paper drew the measurement noise from Julia's global generator, so the
paper's Monte Carlo statistics are not reproduced to the digit.

## Known limitations

The belief dynamics evaluate the execution-error model at the nominal control,
so they do not see the part of the error that scales with the feedback thrust
u − u_nom = K(x̂ − x_nom). On coast arcs, where the nominal control is zero, the
planner therefore treats feedback corrections as nearly free of execution
error, and a policy that relies on strong feedback there can spread more in
closed loop than predicted.

In the Earth-to-Mars case with σ_sh = 8 %, the solver has reached such a local
solution on another run: the normalized Schatten-8 measure of the
Monte Carlo terminal covariance was 2.7 against a predicted 0.91 (0.85 in the
paper). That solution shaped the terminal covariance with strong feedback at
the last two coast stages; setting the gain of either stage to zero removed
the discrepancy, and so did scaling every noise source down, so it was a
second-order effect of the execution error, not a mismatch between the planner
and the Monte Carlo models. The solution in `test/reference/` does not show the
discrepancy (1.02 against a predicted 1.00), but other machines can reach
other local solutions.

Check the predicted covariance against a Monte Carlo evaluation, in particular
for policies with large gains where the nominal control is small.
