using LinearAlgebra

# Unit tests for src/conditioners.jl (+ src/conditioners_lowlevel.jl):
# conditioner constructors, pipeline building, fitting and transforming data,
# and the dim / includes / pickfirst tools.

@testset "conditioners.jl" begin

    @testset "constructors" begin
        @test Tikhonov() isa Tikhonov
        @test Tikhonov(0.01).α == 0.01
        @test_throws ArgumentError Tikhonov(-0.1)

        @test Recenter() isa Recenter
        @test Recenter(PosDefManifold.Fisher).metric == PosDefManifold.Fisher
        @test_throws ArgumentError Recenter(; eVar = -0.1)
        @test_throws ArgumentError Recenter(; minp = 0)
        @test_throws ArgumentError Recenter(; tol = -0.1)

        @test Compress() isa Compress
        @test Equalize() isa Equalize

        @test Shrink() isa Shrink
        @test Shrink(PosDefManifold.Fisher).metric == PosDefManifold.Fisher
        @test_throws ArgumentError Shrink(PosDefManifold.VonNeumann)
        @test_throws ArgumentError Shrink(; refpoint = :median)
        @test_throws ArgumentError Shrink(; epsilon = -0.1)
    end

    @testset "Pipeline & macros" begin
        p = @→ Recenter() Compress()
        @test p isa Pipeline
        @test length(p) == 2
        @test p[1] isa Recenter
        @test p[2] isa Compress

        p2 = @→ Recenter → Shrink()
        @test length(p2) == 2
        @test p2[1] isa Recenter && p2[2] isa Shrink

        p3 = @pipeline Equalize → Shrink
        @test length(p3) == 2
        @test p3[1] isa Equalize && p3[2] isa Shrink

        # an empty pipeline is valid and (see below) does nothing
        pe = Pipeline(())
        @test pe isa Pipeline
        @test isempty(pe)

        # pipeline elements must be of type Conditioner
        @test_throws ErrorException Pipeline((1,))
    end

    @testset "includes & pickfirst" begin
        p = @→ Recenter() Shrink()

        @test includes(p, Recenter)
        @test includes(p, Recenter())
        @test includes(p, Shrink)
        @test includes(p, Shrink(Fisher; radius = 0.1))  # same type, other instance
        @test !includes(p, Compress)
        @test !includes(p, Compress())

        s = pickfirst(p, Shrink)
        @test s isa Shrink
        @test pickfirst(p, Shrink()).radius == s.radius
        @test pickfirst(p, Compress) === nothing

        # pickfirst returns a *copy*: mutating it leaves the pipeline untouched
        s.radius = 0.5
        @test p[2].radius ≠ 0.5
        @test p[2].radius == 0.02
    end

    @testset "dim" begin
        p = @→ Recenter(; eVar = nothing) Shrink()
        # `dim` is also exported by PosDefManifold and PDMats (via Distributions),
        # so it is qualified below to disambiguate from those bindings.
        @test PosDefManifoldML.dim(p) === nothing        # not fitted yet
        @test PosDefManifoldML.dim(@→ Shrink()) === nothing  # no Recenter at all

        P = randP(3, 8)
        fitted = fit!(P, p)
        @test PosDefManifoldML.dim(fitted) == 3          # eVar=nothing → no reduction
    end

    @testset "fit! & transform! per conditioner" begin

        # ---- Tikhonov ----
        P = randP(3, 6); P0 = deepcopy(P)
        p = fit!(P, Tikhonov(0.01))
        @test length(p) == 1 && p[1] isa Tikhonov
        @test p[1].α == 0.01
        @test P[1] ≈ P0[1] + 0.01 * I atol=1e-12
        @test P[2] ≈ P0[2] + 0.01 * I atol=1e-12
        # α=0 (default): nothing is added
        Q = randP(3, 3); Q0 = deepcopy(Q)
        pT = fit!(Q, Tikhonov)
        @test pT[1] isa Tikhonov
        @test Q[1] ≈ Q0[1] atol=1e-12

        # ---- Equalize ----
        P = randP(3, 6); P0 = deepcopy(P)
        p = fit!(P, Equalize())
        @test p[1] isa Equalize
        @test p[1].β isa Vector && length(p[1].β) == 6
        @test all(P[i] ≈ P0[i] * p[1].β[i] for i = 1:6)

        # ---- Compress ----
        P = randP(3, 6); P0 = deepcopy(P)
        p = fit!(P, Compress())
        @test p[1] isa Compress
        @test p[1].β isa Real && p[1].β > 0
        @test all(P[i] ≈ P0[i] * p[1].β for i = 1:6)

        # ---- Shrink ----
        P = randP(3, 6); P0 = deepcopy(P)
        p = fit!(P, Shrink(Fisher; radius = 0.02))
        @test p[1] isa Shrink
        @test p[1].γ isa Real && 0 < p[1].γ
        @test P != P0                  # the matrices were moved in place
        # with the Euclidean metric, shrinking moves points along geodesics to I
        P = randP(3, 6); P0 = deepcopy(P)
        p = fit!(P, Shrink())
        @test p[1] isa Shrink
        @test P != P0

        # ---- Recenter ----
        # transform=true (default): after whitening the Euclidean mean is I
        P = randP(3, 8); P0 = deepcopy(P)
        p = fit!(P, Recenter(; eVar = nothing))
        @test p[1] isa Recenter
        @test p[1].Z isa Matrix && size(p[1].Z) == (3, 3)
        @test sum(P) / length(P) ≈ I atol=1e-8
        # transform=false: P is untouched, parameters are still stored
        P2 = randP(3, 8); P20 = deepcopy(P2)
        p2 = fit!(P2, Recenter(; eVar = nothing); transform = false)
        @test P2 == P20
        @test pickfirst(p2, Recenter).Z isa Matrix
        # the fitted pipeline transforms a testing set with the stored parameter
        Q2 = randP(3, 4); Q20 = deepcopy(Q2)
        transform!(Q2, p2)
        @test Q2 != Q20
    end

    @testset "fit! & transform! on a pipeline" begin
        P = randP(3, 8); P0 = deepcopy(P)
        p = @→ Tikhonov(0.01) Recenter(; eVar = nothing) Compress Equalize Shrink(Fisher; radius = 0.01)
        fitted = fit!(P, p)
        @test fitted isa Pipeline
        @test length(fitted) == 5
        @test pickfirst(fitted, Tikhonov).α == 0.01
        @test pickfirst(fitted, Recenter).Z isa Matrix
        @test pickfirst(fitted, Compress).β isa Real
        @test pickfirst(fitted, Equalize).β isa Vector
        @test pickfirst(fitted, Shrink).γ isa Real
        @test PosDefManifoldML.dim(fitted) == 3
        @test P != P0                     # the pipeline transformed the data

        # testing data is transformed with the parameters learnt on training data
        Q = randP(3, 5); Q0 = deepcopy(Q)
        transform!(Q, fitted)
        @test Q != Q0

        # fit! does not modify the pipeline given as argument
        p0copy = deepcopy(p)
        @test pickfirst(p0copy, Recenter).Z === nothing
        @test pickfirst(p, Recenter).Z === nothing

        # an empty pipeline fits and transforms without doing anything
        pe = Pipeline(())
        r = fit!(P, pe)
        @test r isa Tuple && length(r) == 2 && r[1] === P
        @test isempty(r[2])
        Q2 = randP(3, 3); Q20 = deepcopy(Q2)
        @test transform!(Q2, pe) === Q2
        @test Q2 == Q20

        # transform! with an unfitted Recenter throws
        @test_throws ArgumentError transform!(randP(3, 2), Recenter())
    end
end
