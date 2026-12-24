using Test
using LinearAlgebra
using Random
using SparseArrays
using StaticArrays
using ForwardDiff
using Ferrite
using ConnectorElement

include("reference_spring.jl")

# Example screw fastener (lbf, in)
const FAST_K1 = 58214.726
const FAST_K2 = 2.9e7
const FAST_F = [415.580, 1038.952, 831.161, 419.019]
const FAST_P = [0.0, 0.108379, 0.275670, 0.722158]

@testset verbose = true "ConnectorElement" begin
    @testset verbose = true "rotations" begin;  include("test_rotations.jl");  end
    @testset verbose = true "behaviors" begin;  include("test_behaviors.jl");  end
    @testset verbose = true "element" begin;    include("test_element.jl");    end
    @testset verbose = true "ferrite" begin;    include("test_ferrite.jl");    end
    @testset verbose = true "pinching4" begin;  include("test_pinching4.jl");  end
    @testset verbose = true "fixes" begin;      include("test_fixes.jl");      end
end
