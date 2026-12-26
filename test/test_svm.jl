# Unit tests for src/svm.jl: the LIBSVM wrapper model (fit & predict).
#
# Note: libsvm writes to stderr directly (e.g., "reaching max number of
# iterations") and this cannot be silenced; the tests below tolerate it.

@testset "svm.jl" begin

    A = ℍ([1.98 0.97 0.17; 0.96 1.45 1.37; 0.17 1.37 6.33])
    B = ℍ([1.21 2.82 -1.48; 2.82 7.09 -3.69; -1.48 -3.69 2.00])
    gVec(n, P, Q) = ℍVector([geodesic(Fisher, P, Q, rand(Float64) * 0.1) for j = 1:n])
    PTr = vcat(gVec(16, A, B), gVec(16, B, A))
    PTe = vcat(gVec(10, A, B), gVec(10, B, A))
    yTr = vcat(fill(1, 16), fill(2, 16))
    yTe = vcat(fill(1, 10), fill(2, 10))

    @testset "constructor" begin
        m = SVM()
        @test m isa SVM
        @test m isa SVMmodel
        @test m isa TSmodel
        @test m.svmModel === nothing       # unfitted
        @test SVM(Fisher).metric isa PosDefManifold.Metric
    end

    @testset "fit & predict" begin
        m = fit(SVM(), PTr, yTr; verbose = false)
        @test m isa SVM
        @test m.svmModel !== nothing
        @test m.featDim == 6
        @test m.kernel == Linear           # linear kernel is the default

        yPred = predict(m, PTe, :l; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
        @test all(p -> p ∈ (1, 2), yPred)
        @test predictAcc(yTe, yPred) > 0.6

        # unsupported `what` argument
        purposecheck()
        @test predict(m, PTe, :bad; verbose = false) === nothing
    end

    @testset "non-linear kernel" begin
        m = fit(SVM(), PTr, yTr; kernel = RadialBasis, verbose = false)
        @test m.kernel == RadialBasis
        yPred = predict(m, PTe, :l; verbose = false)
        @test yPred isa IntVector
        @test length(yPred) == 20
    end
end
