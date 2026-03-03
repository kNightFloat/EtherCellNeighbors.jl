#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-01 22:40:10
  @ license: MIT
  @ language: Julia
  @ declaration: EtherCellNeighbors.jl is developed for cellular neighbor search on device.
  @ description: /
 =#

export AbstractDomain, Domain
export gap, gap2, gaps, invgaps, x1, x2, ns, n, nlayers
export inside
export c2lindex, l2cindex, p2cindex, p2lindex
export circulate!

abstract type AbstractDomain{Ti<:Integer,Tf<:AbstractFloat,N} end

struct Domain{Ti<:Integer,Tf<:AbstractFloat,N} <: AbstractDomain{Ti,Tf,N}
    gap_::Tf
    gap2_::Tf # gap * gap
    x1_::SVector{N,Tf} # x1, y1, (z1,)
    x2_::SVector{N,Tf} # x2, y2, (z2,)
    spans_::SVector{N,Tf} # lx, ly, (lz,)
    gaps_::SVector{N,Tf} # gx, gy, (gz,)
    invgaps_::SVector{N,Tf} # 1/gx, 1/gy, (1/gz,)
    ns_::SVector{N,Ti} # nx, ny, (nz,)
    n_::Ti # nx * ny * (nz)
    nlayers_::SVector{N,Ti} # 1, nx, (nx * ny)...
end

@inline function Domain{Ti,Tf,N}(gap::Real, x1, x2) where {Ti<:Integer,Tf<:AbstractFloat,N}
    gap = convert(Tf, gap)
    gap2 = gap * gap
    @assert length(x1) == N "x1 should have $N elements for $N-D domain"
    @assert length(x2) == N "x2 should have $N elements for $N-D domain"
    x1 = SVector{N,Tf}(x1...)
    x2 = SVector{N,Tf}(x2...)
    @assert all(x2 .> x1) "x2 should be greater than x1 in all dimensions"
    spans = x2 .- x1
    ns = floor.(Ti, spans ./ gap)
    n = prod(ns)
    gaps = spans ./ ns
    invgaps = 1 ./ gaps
    nlayers = SVector{N,Ti}(cumprod((1, ns[1:(end-1)]...)))
    return Domain{Ti,Tf,N}(gap, gap2, x1, x2, spans, gaps, invgaps, ns, n, nlayers)
end

@inline function Domain{Ti,Tf}(gap::Real, x1, x2) where {Ti<:Integer,Tf<:AbstractFloat}
    N = length(x1)
    return Domain{Ti,Tf,N}(gap, x1, x2)
end

# * ========== functions for Domain ========== * #

@inline function Base.length(
    domain::Domain{Ti,Tf,N},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :n_)
end

@inline function gap(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :gap_)
end

@inline function gap2(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :gap2_)
end

@inline function gaps(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :gaps_)
end

@inline function invgaps(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :invgaps_)
end

@inline function spans(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :spans_)
end

@inline function x1(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :x1_)
end

@inline function x2(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :x2_)
end

@inline function ns(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :ns_)
end

@inline function n(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :n_)
end

@inline function nlayers(domain::Domain{Ti,Tf,N}) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return getfield(domain, :nlayers_)
end

# * ========== inside function ========== * #

@inline function inside(
    domain::Domain{Ti,Tf,N},
    x::StaticVector{N,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return all(x1(domain) .<= x .<= x2(domain))
end

# * ========== cartesian to linear index function ========== * #

@inline function c2lindex(::Domain{Ti,Tf,1}, c) where {Ti<:Integer,Tf<:AbstractFloat}
    @inbounds return c[1]
end

@inline function c2lindex(domain::Domain{Ti,Tf,2}, c) where {Ti<:Integer,Tf<:AbstractFloat}
    @inbounds return c[1] + nlayers(domain)[2] * (c[2] - Ti(1)) # i + nx * (j - 1)
end

@inline function c2lindex(domain::Domain{Ti,Tf,3}, c) where {Ti<:Integer,Tf<:AbstractFloat}
    @inbounds return c[1] +
                     nlayers(domain)[2] * (c[2] - Ti(1)) +
                     nlayers(domain)[3] * (c[3] - Ti(1)) # i + nx * (j - 1) + nx * ny * (k - 1)
end

# * ========== linear to cartesian index function ========== * #

@inline function l2cindex(
    ::Domain{Ti,Tf,1},
    l::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    @inbounds return (l,)
end

@inline function l2cindex(
    domain::Domain{Ti,Tf,2},
    l::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    nx = ns(domain)[1]
    i = mod1(l, nx)
    j = cld(l, nx)
    return (i, j)
end

@inline function l2cindex(
    domain::Domain{Ti,Tf,3},
    l::Integer,
) where {Ti<:Integer,Tf<:AbstractFloat}
    nx = ns(domain)[1]
    nxy = nlayers(domain)[3]
    i = mod1(l, nx)
    k = cld(l, nxy)
    l -= (k - Ti(1)) * nxy + i
    j = cld(l, nx) + Ti(1)
    return (i, j, k)
end

# * ========== position to cell index function ========== * #

@inline function p2cindex(
    domain::Domain{Ti,Tf,N},
    x::StaticVector{N,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    xs = (x .- x1(domain)) .* invgaps(domain) .+ Ti(1)
    c = min.(ns(domain), map(u -> EtherMaths.unsafe_real(Ti, u), xs))
    return Base.Tuple(max.(Ti(1), c))
end

@inline function p2lindex(
    domain::Domain{Ti,Tf,N},
    x::StaticVector{N,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    c = p2cindex(domain, x)
    return c2lindex(domain, c)
end

# * ========== circulate!(domain, periodic, x) ========== * #

@inline function circulate!(
    ::Domain{Ti,Tf,N},
    ::AbstractPeriodic{N},
    x::StaticVector{N,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat,N}
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{true,false},
    x::StaticVector{2,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    dx = x[1] < x1(domain)[1] ? spans(domain)[1] : (x[1] > x2(domain)[1] ? -spans(domain)[1] : 0)
    x[1] += dx
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{false,true},
    x::StaticVector{2,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    dy = x[2] < x1(domain)[2] ? spans(domain)[2] : (x[2] > x2(domain)[2] ? -spans(domain)[2] : 0)
    x[2] += dy
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,2},
    ::Periodic2D{true,true},
    x::StaticVector{2,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    circulate!(domain, Periodic2D{true,false}(), x)
    circulate!(domain, Periodic2D{false,true}(), x)
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,false,false},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    dx = x[1] < x1(domain)[1] ? spans(domain)[1] : (x[1] > x2(domain)[1] ? -spans(domain)[1] : 0)
    x[1] += dx
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,true,false},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    dy = x[2] < x1(domain)[2] ? spans(domain)[2] : (x[2] > x2(domain)[2] ? -spans(domain)[2] : 0)
    x[2] += dy
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,false,true},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    dz = x[3] < x1(domain)[3] ? spans(domain)[3] : (x[3] > x2(domain)[3] ? -spans(domain)[3] : 0)
    x[3] += dz
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,true,false},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    circulate!(domain, Periodic3D{true,false,false}(), x)
    circulate!(domain, Periodic3D{false,true,false}(), x)
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,false,true},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    circulate!(domain, Periodic3D{true,false,false}(), x)
    circulate!(domain, Periodic3D{false,false,true}(), x)
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{false,true,true},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    circulate!(domain, Periodic3D{false,true,false}(), x)
    circulate!(domain, Periodic3D{false,false,true}(), x)
    return x
end

@inline function circulate!(
    domain::Domain{Ti,Tf,3},
    ::Periodic3D{true,true,true},
    x::StaticVector{3,<:AbstractFloat},
) where {Ti<:Integer,Tf<:AbstractFloat}
    circulate!(domain, Periodic3D{true,false,false}(), x)
    circulate!(domain, Periodic3D{false,true,false}(), x)
    circulate!(domain, Periodic3D{false,false,true}(), x)
    return x
end
