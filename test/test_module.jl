# Unit tests for the public API of module PosDefManifoldML:
# abstract types, model subtypes and the exported symbol table.

@testset "Module & exports" begin

    @testset "abstract types" begin
        @test MLmodel isa Type
        @test PDmodel <: MLmodel
        @test TSmodel <: MLmodel
        @test MDMmodel <: PDmodel
        @test ENLRmodel <: TSmodel
        @test SVMmodel <: TSmodel
        @test Conditioner isa Type
        @test CVresult isa Type
        @test IntVector === Vector{Int}
    end

    @testset "kernel constants" begin
        @test Kernel isa Module                       # LIBSVM.Kernel re-export
        @test Linear isa Kernel.KERNEL
        @test Polynomial isa Kernel.KERNEL
        @test RadialBasis isa Kernel.KERNEL
        @test Sigmoid isa Kernel.KERNEL
        @test Precomputed isa Kernel.KERNEL
    end

    @testset "exported names exist" begin
        exportedNames = [
            :MLmodel, :PDmodel, :TSmodel, :Conditioner, :CVresult, :IntVector,
            :Linear, :Polynomial, :RadialBasis, :Sigmoid, :Precomputed,
            :MDMmodel, :MDM, :fit, :predict, :barycenter, :distances,
            :ENLRmodel, :ENLR,
            :SVMmodel, :SVM, :SVC, :NuSVC, :OneClassSVM, :NuSVR, :EpsilonSVR,
            :LinearSVC, :Linearsolver, :Kernel,
            :CVres, :crval, :cvSetup,
            :confusionMat, :predictAcc, :predictErr, :binaryloss,
            :testCV,
            :tsMap, :tsWeights, :gen2ClassData, :rescale!, :demean!, :normalize!,
            :standardize!, :saveas, :load, :hermVec2tensor, :tensor2hermVec,
            :Pipeline, Symbol("@pipeline"), Symbol("@→"), :Tikhonov, :Recenter, :Compress,
            :Equalize, :Shrink, :fit!, :transform!, :includes, :pickfirst, :dim
        ]
        for s in exportedNames
            @test isdefined(PosDefManifoldML, s)
        end
    end

    @testset "default model constructors" begin
        @test MDM() isa MDMmodel
        @test ENLR() isa ENLRmodel
        @test SVM() isa SVMmodel
        @test MDM().means === nothing                  # unfitted models
        @test ENLR().best === nothing
        @test SVM().svmModel === nothing
    end
end
