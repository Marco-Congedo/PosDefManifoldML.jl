# Unit tests for src/cv.jl: stratified cross-validation setup (cvSetup)
# and the cross-validation accuracy procedure (crval) and its results (CVres).

@testset "cv.jl" begin

    @testset "cvSetup" begin
        y = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

        # seed=0 (default): the original index order is preserved
        indTr, indTe = cvSetup(y, 2)
        @test indTr isa Vector{Vector{Vector{Int}}}
        @test indTe isa Vector{Vector{Vector{Int}}}
        @test indTr == [[[3, 4], [1, 2]], [[4, 5, 6], [1, 2, 3]]]
        @test indTe == [[[1, 2], [3, 4]], [[1, 2, 3], [4, 5, 6]]]

        # 3 folds, seed=0 (docstring values)
        indTr, indTe = cvSetup(y, 3)
        @test indTr == [[[2, 3], [1, 3, 4], [1, 2, 4]],
                        [[3, 4, 5, 6], [1, 2, 5, 6], [1, 2, 3, 4]]]
        @test indTe == [[[1, 4], [2], [3]], [[1, 2], [3, 4], [5, 6]]]

        # With a positive seed the folds are shuffled, but the exact indices
        # depend on the RNG of the running Julia version (the docstring
        # example was generated on an older one). Test the structural
        # properties of stratified cross-validation instead.
        n = [count(==(c), y) for c in 1:2]
        function checkFolds(indTr, indTe, nFolds)
            for c in 1:2
                foldSize = (div(n[c], nFolds), mod(n[c], nFolds))
                @test sort(vcat(indTe[c]...)) == collect(1:n[c])       # each sample is tested exactly once
                # each sample trains in all but one fold (training sets overlap)
                @test sort(vcat(indTr[c]...)) == sort(repeat(collect(1:n[c]), nFolds - 1))
                for f in 1:nFolds
                    # training and test sets are complementary at each fold
                    @test sort(vcat(indTr[c][f], indTe[c][f])) == collect(1:n[c])
                    @test length(indTe[c][f]) == foldSize[1] + (f <= foldSize[2] ? 1 : 0)
                end
            end
        end
        indTr, indTe = cvSetup(y, 2; seed = 1234)
        checkFolds(indTr, indTe, 2)
        indTr, indTe = cvSetup(y, 3; seed = 7)
        checkFolds(indTr, indTe, 3)

        # a given positive seed reproduces the same folds across calls
        @test cvSetup(y, 2; seed = 42) == cvSetup(y, 2; seed = 42)
    end

    @testset "crval" begin
        A = ℍ([1.98 0.97 0.17; 0.96 1.45 1.37; 0.17 1.37 6.33])
        B = ℍ([1.21 2.82 -1.48; 2.82 7.09 -3.69; -1.48 -3.69 2.00])
        gVec(n, P, Q) = ℍVector([geodesic(Fisher, P, Q, rand(Float64) * 0.1) for j = 1:n])
        # two well-separated classes, as in the model unit tests
        PTr = vcat(gVec(10, A, B), gVec(10, B, A))
        yTr = vcat(fill(1, 10), fill(2, 10))

        cv = crval(MDM(), PTr, yTr; nFolds = 2, seed = 1, verbose = false)

        @test cv isa CVres
        @test cv isa CVresult
        @test cv.cvType == "2-fold"
        @test cv.scoring == "balanced accuracy"
        @test cv.modelType == "MDM"
        @test cv.nTrials == 20
        @test cv.matSizes == [3, 3]
        @test cv.predLabels isa Vector{Vector{Vector{Int}}}
        @test length(cv.predLabels) == 2
        @test cv.losses isa Vector{BitVector}
        @test length(cv.losses) == 2
        @test cv.cnfs isa Vector{Matrix{Int}}
        @test length(cv.cnfs) == 2
        # average confusion matrix of proportions
        @test cv.avgCnf isa Matrix
        @test size(cv.avgCnf) == (2, 2)
        @test sum(cv.avgCnf) ≈ 1.0
        # accuracies, one per fold
        @test cv.accs isa Vector{Float64}
        @test length(cv.accs) == 2
        @test cv.avgAcc isa Real
        @test cv.avgAcc > 0.6             # well-separable data
        @test cv.stdAcc isa Real
        # Bayle's test was requested and performed (default hypTest=:Bayle)
        @test cv.z isa Real
        @test cv.p isa Real
        @test 0 <= cv.p <= 1
        @test cv.ms isa Int

        # scoring=:a switches the reported scoring string
        cvA = crval(MDM(), PTr, yTr; nFolds = 2, seed = 1, scoring = :a, verbose = false)
        @test cvA.scoring == "accuracy"

        # outModels=true: also return the model fitted at each fold
        cv2, ℳ = crval(MDM(), PTr, yTr; nFolds = 2, seed = 1, verbose = false, outModels = true)
        @test cv2 isa CVres
        @test length(ℳ) == 2
        @test all(m -> m isa MDMmodel && m.means !== nothing, ℳ)
    end
end
