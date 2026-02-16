#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-10 01:41:14
  @ license: MIT
  @ language: Julia
  @ declaration: EtherCellNeighbors.jl is developed for cellular neighbor search on device.
  @ description: /
 =#

export RecordIndex, RecordPosition, RecordDistance
export @elems_neighbor
export locate!, search!
export radius, @criterion_args
export correct!

abstract type AbstractSearchPolicy end
struct RecordIndex <: AbstractSearchPolicy end
struct RecordPosition <: AbstractSearchPolicy end
struct RecordDistance <: AbstractSearchPolicy end

macro elems_neighbor()
    return esc(
        :(
            (
                nElems,
                iElems,
                fElems,
                containedElemCount,
                containedElemIndex,
                neighborCellCount,
                neighborCellIndex,
            )...
        ),
    )
end

@inline function locate!(
    domain::Domain{Ti,Tf,N},
    idx::Integer,
    nt::NamedTuple,
    nElems::AbstractVector{Ti},
    iElems::AbstractMatrix{Ti},
    fElems::AbstractMatrix{Tf},
    containedElemCount::AbstractVector{Ti},
    containedElemIndex::AbstractMatrix{Ti},
    neighborCellCount::AbstractVector{Ti},
    neighborCellIndex::AbstractMatrix{Ti},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    # * nt.cellindex, nt.movable, nt.x, nt.alive
    # * case here:
    # * 1. movable: cellindex must be calculated again
    # * 2. immovable: if cellindex == 0, then calculate cell index
    # *               if cellindex != 0, cell index does not need to be calculated
    @inbounds cellindex = iElems[idx, nt.cellindex]
    @inbounds if iElems[idx, nt.movable] == 0 && cellindex != 0
        @inbounds elem_in_cell_index = Atomix.@atomic containedElemCount[cellindex] += 1
        @inbounds containedElemIndex[cellindex, elem_in_cell_index] = idx
    else
        x = E2Vector{N,Tf}(idx, nt.x, fElems)
        if inside(domain, x)
            cellindex = p2lindex(domain, x)
            @inbounds iElems[idx, nt.cellindex] = cellindex
            @inbounds elem_in_cell_index = Atomix.@atomic containedElemCount[cellindex] += 1
            @inbounds containedElemIndex[cellindex, elem_in_cell_index] = idx
        else
            @inbounds iElems[idx, nt.alive] = 0
            @inbounds iElems[idx, nt.cellindex] = 0
        end
    end
end

@inline function search!(
    domain::Domain{Ti,Tf,N},
    idx::Integer,
    nt::NamedTuple,
    periodic::AbstractPeriodic,
    search::AbstractSearchPolicy,
    criterion::Function,
    nElems::AbstractVector{Ti},
    iElems::AbstractMatrix{Ti},
    fElems::AbstractMatrix{Tf},
    containedElemCount::AbstractVector{Ti},
    containedElemIndex::AbstractMatrix{Ti},
    neighborCellCount::AbstractVector{Ti},
    neighborCellIndex::AbstractMatrix{Ti},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    # * nt.ncount, nt.cellindex, nt.x, nt.nx, nt.nr
    @inbounds iElems[idx, nt.ncount] = 0
    @inbounds cellindex::Ti = iElems[idx, nt.cellindex]
    @inbounds n_neighbor_cells::Ti = neighborCellCount[cellindex]
    for i_neighbor_cell::Ti = 1:n_neighbor_cells
        @inbounds neighbor_cell_index::Ti = neighborCellIndex[cellindex, i_neighbor_cell]
        @inbounds n_elem_in_neighbor_cell::Ti = containedElemCount[neighbor_cell_index]
        for i_elem::Ti = 1:n_elem_in_neighbor_cell
            @inbounds jdx::Ti = containedElemIndex[neighbor_cell_index, i_elem]
            if idx != jdx
                xi = E2Vector{N,Tf}(idx, nt.x, fElems)
                xj = E2Vector{N,Tf}(jdx, nt.x, fElems)
                x = xi .- xj # MVector
                correct!(domain, periodic, x, cellindex, neighbor_cell_index)
                r2 = mapreduce(a->a*a, +, x)
                if criterion(domain, nt, x, r2, idx, jdx, @elems()) == true
                    record!(idx, jdx, search, nt, x, r2, @elems())
                end
            end
        end
    end
end

# * ========== criterion(domain, nt, x, idx, jdx, @elems()) ========== * #

macro criterion_args()
    return esc(:((domain, nt, x, r2, idx, jdx, @elems())...))
end

@inline function radius(
    domain::Domain{Ti,Tf,N},
    nt::NamedTuple,
    x::StaticVector{N,Tf},
    r2::Tf,
    idx::Integer,
    jdx::Integer,
    @elems(),
)::Bool where {Ti<:Integer,Tf<:AbstractFloat,N}
    return r2 <= gap2(domain)
end

# * ========= record!(idx, jdx, search, nt, x, r2, @elems()) ========== * #

@inline function record!(
    idx::Integer,
    jdx::Integer,
    ::RecordIndex,
    nt::NamedTuple,
    x::StaticVector{N,Tf},
    r2::Tf,
    @elems(),
) where {Tf<:AbstractFloat,N}
    @inbounds iElems[idx, nt.ncount] += 1
    @inbounds neighbor_index = iElems[idx, nt.ncount]
    @inbounds iElems[idx, nt.nindex+neighbor_index-1] = jdx
    return nothing
end

@inline function record!(
    idx::Integer,
    jdx::Integer,
    ::RecordPosition,
    nt::NamedTuple,
    x::StaticVector{N,Tf},
    r2::Tf,
    @elems(),
) where {Tf<:AbstractFloat,N}
    @inbounds iElems[idx, nt.ncount] += 1
    @inbounds neighbor_index = iElems[idx, nt.ncount]
    @inbounds iElems[idx, nt.nindex+neighbor_index-1] = jdx
    xij = E2Vector{N,Tf}(idx, nt.nx, fElems)
    xij .= x
    return nothing
end

@inline function record!(
    idx::Integer,
    jdx::Integer,
    ::RecordDistance,
    nt::NamedTuple,
    x::StaticVector{N,Tf},
    r2::Tf,
    @elems(),
) where {Tf<:AbstractFloat,N}
    @inbounds iElems[idx, nt.ncount] += 1
    @inbounds neighbor_index = iElems[idx, nt.ncount]
    @inbounds iElems[idx, nt.nindex+neighbor_index-1] = jdx
    @inbounds fElems[idx, nt.nr+neighbor_index-1] = sqrt(r2)
    xij = E2Vector{N,Tf}(idx, nt.nx, fElems)
    xij .= x
    return nothing
end

# * ========== correct!(domain, periodic, x, icell, jcell) ========== * #

@inline function correct!(
    ::Domain{Ti,Tf,2},
    ::Periodic2D{false,false},
    x::MVector{2,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{true,false},
    x::MVector{2,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{false,true},
    x::MVector{2,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{true,true},
    x::MVector{2,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    periodic::Periodic3D{false,false,false},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,false,false},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,true,false},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,false,true},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[3] == 1 && cj[3] == ns(domain)[3]
        x[3] += spans(domain)[3]
    elseif ci[3] == ns(domain)[3] && cj[3] == 1
        x[3] -= spans(domain)[3]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,true,false},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,false,true},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    if ci[3] == 1 && cj[3] == ns(domain)[3]
        x[3] += spans(domain)[3]
    elseif ci[3] == ns(domain)[3] && cj[3] == 1
        x[3] -= spans(domain)[3]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,true,true},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    if ci[3] == 1 && cj[3] == ns(domain)[3]
        x[3] += spans(domain)[3]
    elseif ci[3] == ns(domain)[3] && cj[3] == 1
        x[3] -= spans(domain)[3]
    end
    return nothing
end

@inline function correct!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,true,true},
    x::MVector{3,Tf},
    icell::Integer,
    jcell::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    ci = l2cindex(domain, icell)
    cj = l2cindex(domain, jcell)
    if ci[1] == 1 && cj[1] == ns(domain)[1]
        x[1] += spans(domain)[1]
    elseif ci[1] == ns(domain)[1] && cj[1] == 1
        x[1] -= spans(domain)[1]
    end
    if ci[2] == 1 && cj[2] == ns(domain)[2]
        x[2] += spans(domain)[2]
    elseif ci[2] == ns(domain)[2] && cj[2] == 1
        x[2] -= spans(domain)[2]
    end
    if ci[3] == 1 && cj[3] == ns(domain)[3]
        x[3] += spans(domain)[3]
    elseif ci[3] == ns(domain)[3] && cj[3] == 1
        x[3] -= spans(domain)[3]
    end
    return nothing
end
