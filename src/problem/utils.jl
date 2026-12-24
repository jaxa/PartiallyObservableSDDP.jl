

function get_true_indices(arr::Vector{Bool})
    true_indices = Int[]
    for (i, val) in enumerate(arr)
        if val == true
            push!(true_indices, i)
        end
    end
    return true_indices
end

function chi2inv(p, df)
    dist = Chisq(df)
    return quantile(dist, p)
end