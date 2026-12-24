# Loop kernel policy for the dense tensor and covariance kernels.
#
# `LOOP_KERNEL = :turbo` (default) decorates the loops with
# `LoopVectorization.@turbo`. It is needed for run-time performance: without it
# the rank-4 to rank-6 contractions of the full-covariance Hessian run about
# 2.4x slower and the packed Cholesky Hessian about 1.3x slower. It is also the
# main compile-time cost of the first second-order belief derivative in a
# session. `LOOP_KERNEL = :simd` switches to `@inbounds` loops with `@simd` on
# innermost single-index loops, which compile faster but run slower.
const LOOP_KERNEL = :turbo

# Generated tensor kernels are compiled once per array-type signature when they
# are not inlined. Inlining them into every dimension-specialized belief caller
# would recompile them for each configuration without a measurable run-time
# benefit.
const KERNEL_INLINE = false

"""
    @fastloop for ... end

Decorate a loop nest with the package loop-kernel policy: `@inbounds`, plus
`@simd` on every innermost single-variable loop (or `LoopVectorization.@turbo`
when `LOOP_KERNEL === :turbo`). Loop bodies must satisfy the `@simd` contract
(no `break`/`continue`, iterations independent apart from reductions).
"""
macro fastloop(ex)
    return esc(_fastloop_expr(ex))
end

function _fastloop_expr(ex)
    LOOP_KERNEL === :turbo &&
        return Expr(:macrocall, GlobalRef(LoopVectorization, Symbol("@turbo")), LineNumberNode(@__LINE__, @__FILE__), ex)
    return :(@inbounds $(_simd_innermost(ex)))
end

_contains_for(ex) = ex isa Expr && (ex.head === :for || any(_contains_for, ex.args))

# Wrap innermost single-variable `for` loops in `@simd`; multi-variable loop
# heads (`for a in A, b in B`) and outer loops stay plain loops.
function _simd_innermost(ex)
    ex isa Expr || return ex
    if ex.head === :for
        head, body = ex.args
        newbody = _simd_innermost(body)
        loop = Expr(:for, head, newbody)
        single = Meta.isexpr(head, :(=))
        return (single && !_contains_for(newbody)) ? :(@simd $loop) : loop
    end
    return Expr(ex.head, map(_simd_innermost, ex.args)...)
end
