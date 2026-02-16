#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-01-31 22:57:03
  @ license: MIT
  @ language: Julia
  @ declaration: EtherCellNeighbors.jl is developed for cellular neighbor search on device.
  @ description: /
 =#

module EtherCellNeighbors

using Atomix
using KernelAbstractions
using StaticArrays

using EtherMaths
using EtherDevices
using EtherElems
using EtherArrays

export Periodic1D, Periodic2D, Periodic3D
abstract type AbstractPeriodic{N} end
struct Periodic1D{X} <: AbstractPeriodic{1} end
struct Periodic2D{X,Y} <: AbstractPeriodic{2} end
struct Periodic3D{X,Y,Z} <: AbstractPeriodic{3} end

include("Domain.jl")
include("Neighbor.jl")
include("Search.jl")

end # module EtherCellNeighbors
