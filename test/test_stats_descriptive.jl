using LinearAlgebra

# Unit tests for src/stats_descriptive.jl: confusion matrix, prediction
# accuracy and error, and binary error loss.

@testset "stats_descriptive.jl" begin

    yTrue = [1, 1, 1, 2, 2]
    yPred = [1, 1, 1, 1, 2]

    @testset "confusionMat" begin
        CM = confusionMat(yTrue, yPred)
        @test CM == [3 0; 1 1]
        @test CM isa Matrix{Int}
        @test size(CM) == (2, 2)
        # unequal lengths: logs an error and returns nothing
        purposecheck()
        @test confusionMat([1, 1], [1]) === nothing
        # `yTrue` must contain all natural numbers from 1 to the number of classes
        purposecheck()
        @test confusionMat([1, 3], [1, 3]) === nothing
    end

    @testset "predictAcc" begin
        # regular accuracy
        @test predictAcc(yTrue, yPred; scoring=:a) == 0.8
        # balanced accuracy (default)
        @test predictAcc(yTrue, yPred) == 0.75
        @test predictAcc(yTrue, yPred; scoring=:b) == 0.75
        # from a confusion matrix of frequencies (must be diagonal to sum to 1
        # after normalizing by the trace, as predictAcc does)
        @test predictAcc([3 0; 0 3]; scoring=:a) == 1.0
        # from a confusion matrix of proportions
        @test predictAcc([0.6 0.0; 0.2 0.2]; scoring=:a) == 0.8
        @test predictAcc([0.6 0.0; 0.2 0.2]) == 0.75
        # error paths: unequal lengths and proportion matrices not summing to 1
        purposecheck()
        @test predictAcc([1, 1], [1]) === nothing
        purposecheck()
        @test predictAcc([0.5 0.0; 0.0 0.4]) === nothing
    end

    @testset "predictErr" begin
        # complement of accuracy
        @test predictErr(yTrue, yPred; scoring=:a) == 0.2
        @test predictErr(yTrue, yPred) == 0.25
        @test predictErr([0.6 0.0; 0.2 0.2]; scoring=:a) == 0.2
        @test predictErr([3 0; 0 3]; scoring=:a) == 0.0    # diagonal integer CM
        # error path
        purposecheck()
        @test predictErr([1, 1], [1]) === nothing
    end

    @testset "binaryloss" begin
        b = binaryloss(yTrue, yPred)
        @test b isa BitVector
        @test b == [false, false, false, true, false]
        @test sum(b) == 1
        @test binaryloss([1, 2], [1, 1]) == [false, true]
    end
end
