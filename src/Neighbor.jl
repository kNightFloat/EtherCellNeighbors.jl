#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-09 21:49:03
  @ license: MIT
  @ language: Julia
  @ declaration: EtherCellNeighbors.jl is developed for cellular neighbor search on device.
  @ description: /
 =#

export AbstractNeighbor, Neighbor
export apply!, clean!
export @neighbor

abstract type AbstractNeighbor{N} end

struct Neighbor{Ta1<:AbstractArray{<:Integer,1},Ta2<:AbstractArray{<:Integer,2},N} <:
       AbstractNeighbor{N}
    contained_elem_count_::Ta1 # (n,)
    contained_elem_index_::Ta2 # (n, max_per-cell)
    neighbor_cell_count_::Ta1 # (n,)
    neighbor_cell_index_::Ta2 # (n, 3^N)
end

@inline function Neighbor(
    backend::KernelAbstractions.Backend,
    domain::Domain{Ti,Tf,N};
    max_per_cell::Integer = 50,
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    n = length(domain)
    contained_elem_count = KernelAbstractions.zeros(backend, Ti, n)
    contained_elem_index = KernelAbstractions.zeros(backend, Ti, n, max_per_cell)
    neighbor_cell_count = KernelAbstractions.zeros(backend, Ti, n)
    neighbor_cell_index = KernelAbstractions.zeros(backend, Ti, n, 3^N)
    return Neighbor{typeof(contained_elem_count),typeof(contained_elem_index),N}(
        contained_elem_count,
        contained_elem_index,
        neighbor_cell_count,
        neighbor_cell_index,
    )
end

@inline function clean!(neighbor::Neighbor)::Nothing
    KernelAbstractions.fill!(neighbor.contained_elem_count_, 0)
    return nothing
end

@inline function Base.length(neighbor::Neighbor)
    return length(neighbor.contained_elem_count_)
end

@inline function KernelAbstractions.get_backend(neighbor::Neighbor)
    return KernelAbstractions.get_backend(neighbor.contained_elem_count_)
end

@inline function EtherDevices.backend(neighbor::Neighbor)
    return KernelAbstractions.get_backend(neighbor)
end

@inline function EtherDevices.Data(neighbor::Neighbor)
    return neighbor.contained_elem_count_,
    neighbor.contained_elem_index_,
    neighbor.neighbor_cell_count_,
    neighbor.neighbor_cell_index_
end

@inline function EtherDevices.Data(elems::E2Elems, neighbor::Neighbor)
    return ndevice(elems),
    datai(elems),
    dataf(elems),
    neighbor.contained_elem_count_,
    neighbor.contained_elem_index_,
    neighbor.neighbor_cell_count_,
    neighbor.neighbor_cell_index_
end

macro neighbor()
    return esc(
        :(
            (
                containedElemCount,
                containedElemIndex,
                neighborCellCount,
                neighborCellIndex,
            )...
        ),
    )
end

# * ========== record function ========== * #

@inline function record(
    ::Periodic2D{false,false},
    domain::Domain{Ti,Tf,2},
    a::NTuple{2,Ti},
    b::NTuple{2,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] && 1 <= b[2] <= ns(domain)[2]
        return true, b[1], b[2]
    else
        return false, a[1], a[2]
    end
end

@inline function record(
    ::Periodic2D{true,false},
    domain::Domain{Ti,Tf,2},
    a::NTuple{2,Ti},
    b::NTuple{2,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] && 1 <= b[2] <= ns(domain)[2]
        return true, b[1], b[2]
    elseif b[1] == 0 && 1 <= b[2] <= ns(domain)[2]
        return true, ns(domain)[1], b[2]
    elseif b[1] == ns(domain)[1] + 1 && 1 <= b[2] <= ns(domain)[2]
        return true, 1, b[2]
    else
        return false, a[1], a[2]
    end
end

@inline function record(
    ::Periodic2D{false,true},
    domain::Domain{Ti,Tf,2},
    a::NTuple{2,Ti},
    b::NTuple{2,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] && 1 <= b[2] <= ns(domain)[2]
        return true, b[1], b[2]
    elseif 1 <= b[1] <= ns(domain)[1] && b[2] == 0
        return true, b[1], ns(domain)[2]
    elseif 1 <= b[1] <= ns(domain)[1] && b[2] == ns(domain)[2] + 1
        return true, b[1], 1
    else
        return false, a[1], a[2]
    end
end

@inline function record(
    ::Periodic2D{true,true},
    domain::Domain{Ti,Tf,2},
    a::NTuple{2,Ti},
    b::NTuple{2,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    return true, mod1(b[1], ns(domain)[1]), mod1(b[2], ns(domain)[2])
end

# * 3d false, false, false
@inline function record(
    ::Periodic3D{false,false,false},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    else
        return false, a[1], a[2], a[3]
    end
end

# * 3d true, true, true
@inline function record(
    ::Periodic3D{true,true,true},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    return true,
    mod1(b[1], ns(domain)[1]),
    mod1(b[2], ns(domain)[2]),
    mod1(b[3], ns(domain)[3])
end

# * 3d true, false, false
@inline function record(
    ::Periodic3D{true,false,false},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif b[1] == 0 && 1 <= b[2] <= ns(domain)[2] && 1 <= b[3] <= ns(domain)[3]
        return true, ns(domain)[1], b[2], b[3]
    elseif b[1] == ns(domain)[1] + 1 &&
           1 <= b[2] <= ns(domain)[2] &&
           1 <= b[3] <= ns(domain)[3]
        return true, 1, b[2], b[3]
    else
        return false, a[1], a[2], a[3]
    end
end

# * 3d false, true, false
@inline function record(
    ::Periodic3D{false,true,false},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif 1 <= b[1] <= ns(domain)[1] && b[2] == 0 && 1 <= b[3] <= ns(domain)[3]
        return true, b[1], ns(domain)[2], b[3]
    elseif 1 <= b[1] <= ns(domain)[1] &&
           b[2] == ns(domain)[2] + 1 &&
           1 <= b[3] <= ns(domain)[3]
        return true, b[1], 1, b[3]
    else
        return false, a[1], a[2], a[3]
    end
end

# * 3d false, false, true
@inline function record(
    ::Periodic3D{false,false,true},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif 1 <= b[1] <= ns(domain)[1] && 1 <= b[2] <= ns(domain)[2] && b[3] == 0
        return true, b[1], b[2], ns(domain)[3]
    elseif 1 <= b[1] <= ns(domain)[1] &&
           1 <= b[2] <= ns(domain)[2] &&
           b[3] == ns(domain)[3] + 1
        return true, b[1], b[2], 1
    else
        return false, a[1], a[2], a[3]
    end
end

# * 3d true, true, false
@inline function record(
    ::Periodic3D{true,true,false},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif b[3] == 0 || b[3] == ns(domain)[3] + 1
        return false, a[1], a[2], ns(domain)[3]
    else
        return true, mod1(b[1], ns(domain)[1]), mod1(b[2], ns(domain)[2]), b[3]
    end
end

# * 3d true, false, true
@inline function record(
    ::Periodic3D{true,false,true},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif b[2] == 0 || b[2] == ns(domain)[2] + 1
        return false, a[1], ns(domain)[2], a[3]
    else
        return true, mod1(b[1], ns(domain)[1]), b[2], mod1(b[3], ns(domain)[3])
    end
end

# * 3d false, true, true
@inline function record(
    ::Periodic3D{false,true,true},
    domain::Domain{Ti,Tf,3},
    a::NTuple{3,Ti},
    b::NTuple{3,Ti},
) where {Ti<:Integer,Tf<:AbstractFloat}
    if 1 <= b[1] <= ns(domain)[1] &&
       1 <= b[2] <= ns(domain)[2] &&
       1 <= b[3] <= ns(domain)[3]
        return true, b[1], b[2], b[3]
    elseif b[1] == 0 || b[1] == ns(domain)[1] + 1
        return false, ns(domain)[1], a[2], a[3]
    else
        return true, b[1], mod1(b[2], ns(domain)[2]), mod1(b[3], ns(domain)[3])
    end
end

# * ========== device apply periodic ========== * #

@inline function apply!(
    periodic::AbstractPeriodic{N},
    domain::Domain{Ti,Tf,N},
    neighbor::Neighbor{Ta1,Ta2,N};
    n_threads::Integer = 8,
)::Nothing where {
    Ti<:Integer,
    Tf<:AbstractFloat,
    Ta1<:AbstractArray{<:Integer,1},
    Ta2<:AbstractArray{<:Integer,2},
    N,
}
    KernelAbstractions.fill!(neighbor.neighbor_cell_count_, Ti(0))
    KernelAbstractions.fill!(neighbor.neighbor_cell_index_, Ti(0))
    device_apply!(KernelAbstractions.get_backend(neighbor), n_threads)(
        periodic,
        domain,
        neighbor.neighbor_cell_count_,
        neighbor.neighbor_cell_index_,
        ndrange = (length(domain),),
    )
    KernelAbstractions.synchronize(KernelAbstractions.get_backend(neighbor))
    return nothing
end

@kernel function device_apply!(
    periodic::Periodic2D,
    domain::Domain{Ti,Tf,2},
    neighbor_cell_count::AbstractArray{<:Integer,1},
    neighbor_cell_index::AbstractArray{<:Integer,2},
) where {Ti<:Integer,Tf<:AbstractFloat}
    idx::Ti = @index(Global)
    i, j = l2cindex(domain, idx)
    for di = -1:1
        ii::Ti = i + di
        for dj = -1:1
            jj::Ti = j + dj
            r, ix, jx = record(periodic, domain, (i, j), (ii, jj))
            if r == true
                @inbounds neighbor_cell_count[idx] += Ti(1)
                @inbounds neighbor_cell_index[idx, neighbor_cell_count[idx]] =
                    Ti(c2lindex(domain, (ix, jx)))
            end
        end
    end
end

@kernel function device_apply!(
    periodic::Periodic3D,
    domain::Domain{Ti,Tf,3},
    neighbor_cell_count::AbstractArray{<:Integer,1},
    neighbor_cell_index::AbstractArray{<:Integer,2},
) where {Ti<:Integer,Tf<:AbstractFloat}
    idx::Ti = @index(Global)
    i, j, k = l2cindex(domain, idx)
    for di = -1:1
        ii::Ti = i + di
        for dj = -1:1
            jj::Ti = j + dj
            for dk = -1:1
                kk::Ti = k + dk
                r, ix, jx, kx = record(periodic, domain, (i, j, k), (ii, jj, kk))
                if r == true
                    @inbounds neighbor_cell_count[idx] += Ti(1)
                    @inbounds neighbor_cell_index[idx, neighbor_cell_count[idx]] =
                        Ti(c2lindex(domain, (ix, jx, kx)))
                end
            end
        end
    end
end
