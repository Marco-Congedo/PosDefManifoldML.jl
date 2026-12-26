# Unit tests for src/enlr.jl: the ENLR (elastic net logistic regression) model.

# Same separable two-class data idiom as in test_mdm.jl.

@testset "enlr.jl" begin

    A = ℍ([1.98 0.97 0.17; 0.96 1.45 1.37; 0.17 1.37 6.33])
    B = ℍ([1.21 2.82 -1.48; 2.82 7.09 -3.69; -1.48 -3.69 2.00])
    gVec(n, P, Q) = ℍVector([geodesic(Fisher, P, Q, rand(Float64) * 0.1) for j = 1:n])
    PTr = vcat(gVec(16, A, B), gVec(16, B, A))
    PTe = vcat(gVec(10, A, B), gVec(10, B, A))
    yTr = vcat(fill(1, 16), fill(2, 16))
    yTe = vcat(fill(1, 10), fill(2, 10))

    @testset "constructor" begin
        m = ENLR()
        @test m isa ENLR
        @test m isa ENLRmodel
        @test m isa TSmodel
        @test m.best === nothing           # unfitted
        @test m.path === nothing
    end

    @testset "fit & predict (fitType=:all)" begin
        m = fit(ENLR(), PTr, yTr; verbose = false, fitType = :all)
        @test m.best !== nothing
        @test m.path !== nothing
        @test m.featDim == 6

        yPred = predict(m, PTe, :l, :best; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
        @test all(p -> p ∈ (1, 2), yPred)
        @test predictAcc(yTe, yPred) > 0.6

        # probabilities
        Pr = predict(m, PTe, :p; verbose = false)      # fitType=:best is the default
        @test length(Pr) == 20
        @test all(v -> length(v) == 2 && all(x -> 0 <= x <= 1, v), Pr)

        # output functions
        F = predict(m, PTe, :f; verbose = false)
        @test length(F) == 20
        @test all(isfinite, F)
    end

    @testset "predict from the regularization path" begin
        m = fit(ENLR(), PTr, yTr; verbose = false, fitType = :all)
        yPred = predict(m, PTe, :l, :path, 1; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
    end

    @testset "error paths" begin
        m = fit(ENLR(), PTr, yTr; verbose = false, fitType = :path)
        @test m.best === nothing                       # only the path was fitted
        # predicting from the best model requires it to have been fitted
        purposecheck()
        @test predict(m, PTe, :l, :best; verbose = false) === nothing
        # unsupported `what` argument
        purposecheck()
        @test predict(m, PTe, :bad; verbose = false) === nothing
    end

    @testset "tangent-space (matrix) input" begin
        XTr, G⁻½ = tsMap(Fisher, PTr)
        XTe = tsMap(Fisher, PTe; meanISR = G⁻½)
        m = fit(ENLR(), XTr, yTr; verbose = false)
        @test m.featDim == 6
        yPred = predict(m, XTe, :l; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
    end
end
