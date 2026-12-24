# === Auto-generated tensor outer product kernels ===
const _OUTER_SPECS = [
    (2, 2, [:1324, :1342, :1432, :2314, :2341, :2431, :4123]),
    (2, 3, [:13245, :13425, :14235, :14253, :14523, :15234, :15342, :15423, :15432, :24153, :41235, :41253]),
    (2, 4, [:134256, :143256, :152436, :251436]),
    (3, 2, [:13452, :13542, :14325, :15342, :24315, :25341, :41523]),
    (4, 2, [:135642, :145623, :145632, :153426, :163425, :253416]),
]

@gen_outerproducts _OUTER_SPECS

@inline function sym4_first2!(T)  # T[a,b,c,d] -> 0.5*(T + Tᵀ_ab)
    A1, A2, A3, A4 = axes(T,1), axes(T,2), axes(T,3), axes(T,4)
    @inbounds for a in A1
        for b in (first(A2)+a-first(A1)+1):last(A2)
            @fastloop for c in A3, d in A4
                s = 0.5*(T[a,b,c,d] + T[b,a,c,d])
                T[a,b,c,d] = s
                T[b,a,c,d] = s
            end
        end
    end
    return T
end

@inline function sym5_first2!(T)  # T[a,b,c,d,e] -> 0.5*(T + Tᵀ_ab)
    A1, A2, A3, A4, A5 = axes(T,1), axes(T,2), axes(T,3), axes(T,4), axes(T,5)
    @inbounds for a in A1
        for b in (first(A2)+a-first(A1)+1):last(A2)
            @fastloop for c in A3, d in A4, e in A5
                s = 0.5*(T[a,b,c,d,e] + T[b,a,c,d,e])
                T[a,b,c,d,e] = s
                T[b,a,c,d,e] = s
            end
        end
    end
    return T
end

@inline function sym6_first2!(T)  # T[a,b,c,d,e,f] -> 0.5*(T + Tᵀ_ab)
    A1, A2, A3, A4, A5, A6 = axes(T,1), axes(T,2), axes(T,3), axes(T,4), axes(T,5), axes(T,6)
    @inbounds for a in A1
        for b in (first(A2)+a-first(A1)+1):last(A2)
            @fastloop for c in A3, d in A4, e in A5, f in A6
                s = 0.5*(T[a,b,c,d,e,f] + T[b,a,c,d,e,f])
                T[a,b,c,d,e,f] = s
                T[b,a,c,d,e,f] = s
            end
        end
    end
    return T
end
