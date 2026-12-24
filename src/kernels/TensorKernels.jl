"""
    TensorKernels

Dense tensor contraction and outer-product kernels used by the belief
derivatives and by the DDP solvers.

The kernels are generated from index specifications and decorated with
`LoopVectorization.@turbo` (through `@fastloop`). They only see `Array`/`SubArray`
arguments, so their compilation does not depend on the problem.
"""
module TensorKernels

using LoopVectorization
using PrecompileTools: @setup_workload, @compile_workload

include("loops.jl")
include("codegen.jl")
include("contraction.jl")
include("outerproduct.jl")

"""Names of the generated kernels and helpers bound in the parent module."""
const KERNEL_NAMES = Tuple(sort!([n for n in names(@__MODULE__; all=true)
    if occursin(r"^(contract_(set|add)_\d+(_\d+)?!|outer_(set|add)_\d+!|sym[456]_first2!)$", String(n))]))

for n in KERNEL_NAMES
    @eval export $n
end
export @fastloop, LOOP_KERNEL, KERNEL_INLINE, KERNEL_NAMES

include("precompile.jl")

end
