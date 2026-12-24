using Test
using PartiallyObservableSDDP
const PO = PartiallyObservableSDDP

# POSDDP_FULL_REFERENCE=1 also runs the CRTBP and Earth-Mars reference
# comparisons (several minutes each).
@testset "PartiallyObservableSDDP" begin
    include("feature_matrix_test.jl")
    include("belief_expansion_test.jl")
    include("quickstart_test.jl")
    include("allocation_test.jl")
    include("reference_test.jl")
end
