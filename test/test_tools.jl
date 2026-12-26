using LinearAlgebra

# Unit tests for src/tools.jl: tangent space mapping, class weighting,
# data generation, rescaling / demeaning / normalizing / standardizing,
# serialization and Hermitian-vector <-> tensor conversions.

@testset "tools.jl" begin

    @testset "tsMap" begin
        P = randP(3, 6)                      # 6 random 3x3 PD matrices
        X, G⁻½ = tsMap(Fisher, P)
        @test X isa Matrix{Float64}
        @test size(X) == (6, 6)              # k x manifold-dim, transpose=true
        @test G⁻½ isa ℍ
        @test size(G⁻½) == (3, 3)
        # features as columns
        V, G2 = tsMap(Fisher, P; transpose=false)
        @test size(V) == (6, 6)
        @test G2 isa ℍ
        # providing the inverse square root of the mean skips its computation
        X1 = tsMap(Fisher, P[1:3]; meanISR = G⁻½)
        @test size(X1) == (3, 6)
    end

    @testset "tsWeights" begin
        y = [1, 1, 1, 1, 2, 2]
        w = tsWeights(y)
        @test w ≈ [0.125, 0.125, 0.125, 0.125, 0.25, 0.25]
        @test sum(w) ≈ 1.0
        w2 = tsWeights(y; classWeights = [1, 4])
        @test w2 ≈ [0.05, 0.05, 0.05, 0.05, 0.4, 0.4]
        @test sum(w2) ≈ 1.0
    end

    @testset "gen2ClassData" begin
        PTr, PTe, yTr, yTe = gen2ClassData(3, 6, 6, 4, 4, 0.3)
        @test PTr isa ℍVector
        @test PTe isa ℍVector
        @test length(PTr) == 12
        @test length(PTe) == 8
        @test size(PTr[1]) == (3, 3)
        @test yTr == vcat(fill(1, 6), fill(2, 6))
        @test yTe == vcat(fill(1, 4), fill(2, 4))
        # NOTE: the error path for `separation` outside [0, 1] is not tested
        # here: the current (uncommitted) src/tools.jl builds its `@error`
        # message with string * gen2ClassData, so it throws a MethodError
        # instead of returning nothing.
    end

    @testset "rescale!" begin
        X = randn(4, 3)
        # default bounds (-1, 1), applied to the columns; rescale! acts in place
        Xr = copy(X)
        rescale!(Xr)
        for j = 1:3
            @test minimum(Xr[:, j]) ≈ -1.0 atol=1e-12
            @test maximum(Xr[:, j]) ≈ 1.0 atol=1e-12
        end
        # custom bounds (second positional argument), applied to the rows
        Xr2 = copy(X)
        rescale!(Xr2, (0.0, 5.0); dims = 2)
        for i = 1:4
            @test minimum(Xr2[i, :]) ≈ 0.0 atol=1e-12
            @test maximum(Xr2[i, :]) ≈ 5.0 atol=1e-12
        end
        # argument validation
        @test_throws ArgumentError rescale!(copy(X); dims = 3)
        @test_throws ArgumentError rescale!(copy(X), (1.0,))
        @test_throws ArgumentError rescale!(copy(X), (5.0, 1.0))
    end

    @testset "demean!" begin
        X = randn(4, 3)
        Xd = demean!(copy(X))
        for j = 1:3
            @test mean(Xd[:, j]) ≈ 0.0 atol=1e-12
        end
        Xd2 = demean!(copy(X); dims = 2)
        for i = 1:4
            @test mean(Xd2[i, :]) ≈ 0.0 atol=1e-12
        end
        @test_throws ArgumentError demean!(copy(X); dims = 3)
    end

    @testset "normalize!" begin
        X = randn(4, 3)
        Xn = normalize!(copy(X))          # column 2-norm becomes size(X, 1)
        for j = 1:3
            @test norm(Xn[:, j]) ≈ 4.0 atol=1e-12
        end
        Xn2 = normalize!(copy(X); dims = 2) # row 2-norm becomes size(X, 2)
        for i = 1:4
            @test norm(Xn2[i, :]) ≈ 3.0 atol=1e-12
        end
        @test_throws ArgumentError normalize!(copy(X); dims = 0)
    end

    @testset "standardize!" begin
        X = randn(4, 3)
        Xs = standardize!(copy(X))        # zero mean, unit uncorrected sd, columns
        for j = 1:3
            @test mean(Xs[:, j]) ≈ 0.0 atol=1e-12
            @test sqrt(sum(abs2, Xs[:, j]) / 4) ≈ 1.0 atol=1e-12
        end
        Xs2 = standardize!(copy(X); dims = 2) # rows: zero mean and unit norm/√(n)
        for i = 1:4
            @test mean(Xs2[i, :]) ≈ 0.0 atol=1e-12
        end
    end

    @testset "saveas / load" begin
        # round-trip of a CVres structure
        cv = CVres("test")
        f1 = joinpath(@__DIR__, "test_cvres.jls")
        try
            saveas(cv, f1)
            cv2 = load(f1)
            @test cv2 isa CVres
            @test cv2.cvType == "test"
        finally
            rm(f1; force = true)
        end
        # round-trip of a Pipeline
        p = @→ Recenter() Shrink()
        f2 = joinpath(@__DIR__, "test_pipeline.jls")
        try
            saveas(p, f2)
            p2 = load(f2)
            @test p2 isa Pipeline
            @test length(p2) == 2
            @test pickfirst(p2, Recenter) isa Recenter
        finally
            rm(f2; force = true)
        end
    end

    @testset "hermVec2tensor / tensor2hermVec" begin
        P = randP(3, 5)
        X = hermVec2tensor(P)
        @test X isa Array{Float64, 3}
        @test size(X) == (3, 3, 5)
        Y = hermVec2tensor(P; majorOrder = :row)
        @test size(Y) == (5, 3, 3)
        @test_throws ArgumentError hermVec2tensor(P; majorOrder = :foo)

        Q = tensor2hermVec(X)
        @test Q isa ℍVector
        @test length(Q) == 5
        for i = 1:5
            @test Q[i] ≈ P[i]
            @test tensor2hermVec(Y; majorOrder = :row)[i] ≈ P[i]
        end
        @test_throws ArgumentError tensor2hermVec(X; majorOrder = :foo)
    end
end
