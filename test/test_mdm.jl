# Unit tests for src/mdm.jl: the MDM model (fit, predict, barycenter, distances).

# Two-class training and testing sets made of points near the two ends of the
# Fisher geodesic between two fixed matrices A and B, hence strongly separable.

@testset "mdm.jl" begin

    A = ℍ([1.98 0.97 0.17; 0.96 1.45 1.37; 0.17 1.37 6.33])
    B = ℍ([1.21 2.82 -1.48; 2.82 7.09 -3.69; -1.48 -3.69 2.00])
    gVec(n, P, Q) = ℍVector([geodesic(Fisher, P, Q, rand(Float64) * 0.1) for j = 1:n])
    PTr = vcat(gVec(16, A, B), gVec(16, B, A))
    PTe = vcat(gVec(10, A, B), gVec(10, B, A))
    yTr = vcat(fill(1, 16), fill(2, 16))
    yTe = vcat(fill(1, 10), fill(2, 10))

    @testset "constructor" begin
        m = MDM()
        @test m isa MDM
        @test m isa MDMmodel
        @test m isa PDmodel
        @test m.means === nothing          # unfitted
        @test MDM(Fisher).metric isa PosDefManifold.Metric
        @test MDM(logEuclidean).metric isa PosDefManifold.Metric
    end

    @testset "fit & predict" begin
        m = fit(MDM(), PTr, yTr; verbose = false)
        @test m isa MDM
        @test m.means isa ℍVector
        @test length(m.means) == 2
        @test size(m.means[1]) == (3, 3)
        @test m.featDim == 6               # 3 × (3+1) ÷ 2

        yPred = predict(m, PTe, :l; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
        @test all(p -> p ∈ (1, 2), yPred)
        @test predictAcc(yTe, yPred) > 0.6

        # shorthand :labels == :l
        @test predict(m, PTe, :labels; verbose = false) == yPred

        Pr = predict(m, PTe, :p; verbose = false)
        @test length(Pr) == 20
        @test all(v -> length(v) == 2 && all(x -> 0 <= x <= 1, v), Pr)
        @test all(v -> isapprox(sum(v), 1.0; atol = 1e-10), Pr)

        F = predict(m, PTe, :f; verbose = false)
        @test length(F) == 20
        @test all(v -> length(v) == 2 && all(isfinite, v), F)

        # unsupported `what` argument
        purposecheck()
        @test predict(m, PTe, :bad; verbose = false) === nothing
    end

    @testset "barycenter" begin
        C = barycenter(Fisher, PTr)
        @test C isa ℍ
        @test size(C) == (3, 3)
        # weighted barycenter (tsWeights balances the classes)
        C2 = barycenter(Fisher, PTr; w = tsWeights(yTr))
        @test C2 isa ℍ
        @test size(C2) == (3, 3)
    end

    @testset "distances" begin
        m = fit(MDM(), PTr, yTr; verbose = false)
        D = distances(Fisher, m.means, PTe)
        @test size(D) == (2, 20)           # z x k matrix of squared distances
        @test all(d -> d >= 0, D)
        @test all(isfinite, D)
        # `scale=true` divides by the matrix size (3)
        D0 = distances(Fisher, m.means, PTe; scale = false)
        @test D0 ≈ D .* 3.0 atol=1e-10
    end
end
