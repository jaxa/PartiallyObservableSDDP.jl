struct NotImplementedError <: Exception
    msg::String
end

function Base.showerror(io::IO, err::NotImplementedError)
    print(io, "NotImplementedError: ")
    print(io, err.msg)
end

using LinearAlgebra: BlasFloat, BlasInt
using LinearAlgebra.BLAS: @blasfunc

@inline to_unitrange(v::AbstractVector{<:Integer}) =
    is_unitrangeable(v) ? (first(v):last(v)) : nothing

function to_psd!(A; eps_rel = 1e-12, scale = :inf)
    @. A = 0.5*(A + A')

    if !isposdef(A)
        _shift_diagonal_for_psd!(A, eps_rel, scale)
    end
    return A
end

# The same with `work` (a matrix of the size of A) as the scratch of the
# positive-definiteness test. The broadcast above copies A' (it aliases A) and
# `isposdef` factorizes a copy; these average in place and factorize into
# `work`, with the same arithmetic, so the result is bitwise the same.
function to_psd!(A::StridedMatrix{T}, work::StridedMatrix{T}; eps_rel = 1e-12, scale = :inf) where {T<:LinearAlgebra.BlasReal}
    n = LinearAlgebra.checksquare(A)
    size(work) == size(A) || throw(DimensionMismatch("work must have the size of A"))
    @inbounds for j in 1:n
        A[j, j] = 0.5 * (A[j, j] + A[j, j])
        for i in j+1:n
            a, b = A[i, j], A[j, i]
            A[i, j] = 0.5 * (a + b)
            A[j, i] = 0.5 * (b + a)
        end
    end
    # isposdef(A) == ishermitian(A) && isposdef(cholesky(Hermitian(A); check=false)).
    positive = ishermitian(A) && (copyto!(work, A); LinearAlgebra.LAPACK.potrf!('U', work)[2] == 0)
    positive || _shift_diagonal_for_psd!(A, eps_rel, scale)
    return A
end
to_psd!(A, work; kwargs...) = to_psd!(A; kwargs...)

function _shift_diagonal_for_psd!(A, eps_rel, scale)
    s = scale === :trace ? max(1.0, abs(tr(A))/size(A,1)) :
        scale === :fro   ? max(1.0, norm(A)) :
                        max(1.0, opnorm(A, Inf))
    @inbounds for i in 1:size(A,1)
        A[i,i] += eps_rel * s
    end
    return A
end
