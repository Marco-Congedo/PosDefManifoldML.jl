# Unit tests for src/stats_inferential.jl: Bayle's test on the error losses
# stored in a cross-validation (testCV).
#
# Expected values are verified against hand computations:
#  - [[3 0; 0 3], [2 1; 1 2]]: e=1/6, σ=√(2/15), N=12, z=-√10≈-3.1623 (with the
#    expected loss set to 0.5), p=Φ(z) (left-tailed test), ase=σ.
#  - with `expected=0.0`: same data, z=+√10/2≈1.5811 and p=Φ(z).
#  - BitVector losses with N=8: δ=3/8, σ=√(7/24), z≈1.96396,
#    p (two-sided) = 2Φ(-z).
# The standard normal CDF Φ is taken from Distributions, a direct dependency
# (the package itself uses it in `_pvalue`).

using Distributions

@testset "stats_inferential.jl" begin

    @testset "testCV on confusion matrices" begin
        𝐂 = [[3 0; 0 3], [2 1; 1 2]]
        z, p, ase = testCV(𝐂)
        @test z ≈ -sqrt(10.0)
        @test ase ≈ sqrt(2 / 15)
        # p = Φ(z) (left-tailed test), with Φ the standard normal CDF
        @test p ≈ cdf(Normal(), z) atol=1e-12
        @test 7e-4 < p < 8.5e-4    # z≈-3.16 → p≈7.8e-4

        # setting `expected` explicitly is equivalent to :randomchance here
        z2, p2, ase2 = testCV(𝐂; expected=0.5)
        @test (z2, p2, ase2) == (z, p, ase)

        # a different expected loss changes the statistic sign/size
        z3, p3, ase3 = testCV(𝐂; expected=0.0)
        @test z3 ≈ sqrt(10.0) / 2    # (1/6) / (√(2/15)/√12) = √10/2
        @test p3 ≈ cdf(Normal(), z3) atol=1e-12
        @test 0.94 < p3 < 0.95       # z3≈1.58 → p≈0.943
        @test ase3 ≈ ase
    end

    @testset "testCV on binary error losses" begin
        𝐞₁ = [BitVector([1, 1, 0, 0]), BitVector([1, 0, 0, 0])]
        𝐞₂ = [BitVector([0, 0, 0, 0]), BitVector([0, 0, 0, 0])]
        z, p, ase = testCV(𝐞₁, 𝐞₂)
        @test ase ≈ sqrt(7 / 24)
        @test z ≈ 1.963961 atol=1e-5
        # p (two-sided) = 2Φ(-z)
        @test p ≈ 2 * cdf(Normal(), -z) atol=1e-12
        @test 0.04 < p < 0.06       # z≈1.96 → p≈0.0495
    end

    @testset "testCV on a CVres structure" begin
        cv = CVres("2-fold", "accuracy", "MDM", 12, [6, 6],
                   nothing, nothing, [[3 0; 0 3], [2 1; 1 2]],
                   nothing, nothing, nothing, nothing, 0.0, 0.0, 0)
        z, p, ase = testCV(cv)
        @test (z, p, ase) == testCV(cv.cnfs)
        @test z ≈ -sqrt(10.0)
    end
end
