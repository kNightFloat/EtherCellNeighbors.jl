#=
  @ author: ChenyuBao <chenyu.bao@outlook.com>
  @ date: 2026-02-09 20:06:54
  @ license: MIT
  @ language: Julia
  @ declaration: EtherCellNeighbors.jl is developed for cellular neighbor search on device.
  @ description: /
 =#

using Test
using StaticArrays
using KernelAbstractions

using EtherCellNeighbors
using EtherDevices
using EtherElems

Ti = Int32
Tf = Float32

@testset "Domain" begin
    @testset "Domain 2D" begin
        x1 = (-1.0, -2.0)
        x2 = (3.0, 3.0)
        gap = 0.15
        x1 = SVector{2,Tf}(x1...)
        x2 = SVector{2,Tf}(x2...)
        domain = Domain{Ti,Tf}(gap, x1, x2)
        @test EtherCellNeighbors.x1(domain) == x1
        @test EtherCellNeighbors.x2(domain) == x2
        @test EtherCellNeighbors.gap(domain) ≈ gap
        @test gap2(domain) ≈ gap * gap
        @test ns(domain) == SVector(26, 33)
        @test n(domain) == 26 * 33
        @test gaps(domain) ≈ SVector{2,Tf}(4.0 / 26, 5.0 / 33)
        @test invgaps(domain) ≈ SVector{2,Tf}(26 / 4.0, 33 / 5.0)
        @test nlayers(domain) == SVector(1, 26)

        @test inside(domain, SVector(1.5, 0.3)) == true
        @test inside(domain, SVector(-1.5, 0.3)) == false
        @test c2lindex(domain, (2, 3)) == 2 + 26 * (3 - 1) # i + nx * (j - 1)
        @test l2cindex(domain, 2 + 26 * (3 - 1)) == (2, 3)
        @test p2cindex(domain, SVector(1.5, 0.3)) == (17, 16)
        @test p2lindex(domain, SVector(1.5, 0.3)) == 17 + 26 * (16 - 1)
    end
    @testset "Domain 3D" begin
        x1 = (0.0, 0.0, 0.0)
        x2 = (0.4, 0.5, 0.7)
        gap = 0.15
        x1 = SVector{3,Tf}(x1...)
        x2 = SVector{3,Tf}(x2...)
        domain = Domain{Ti,Tf}(gap, x1, x2)
        @test EtherCellNeighbors.x1(domain) == x1
        @test EtherCellNeighbors.x2(domain) == x2
        @test EtherCellNeighbors.gap(domain) ≈ gap
        @test gap2(domain) ≈ gap * gap
        @test ns(domain) == SVector(2, 3, 4)
        @test n(domain) == 2 * 3 * 4
        @test gaps(domain) ≈ SVector{3,Tf}(0.4 / 2, 0.5 / 3, 0.7 / 4)
        @test invgaps(domain) ≈ SVector{3,Tf}(2 / 0.4, 3 / 0.5, 4 / 0.7)
        @test nlayers(domain) == SVector(1, 2, 6)

        @test inside(domain, SVector(0.1, 0.2, 0.3)) == true
        @test inside(domain, SVector(0.5, 0.2, 0.3)) == false
        @test c2lindex(domain, (1, 2, 3)) == 15
        @test l2cindex(domain, 15) == (1, 2, 3)
        @test p2cindex(domain, SVector(0.3, 0.32, 0.36)) == (2, 2, 3)
        @test p2lindex(domain, SVector(0.3, 0.32, 0.36)) == 16
    end
end

@testset "Neighbor" begin
    @testset "Neighbor 2D" begin
        domain = Domain{Ti,Tf}(0.15, (0.1, 0.2), (0.9, 0.9))
        neighbor = Neighbor(CPU(), domain)
        periodic = Periodic2D{false,false}()
        apply!(periodic, domain, neighbor)
        @test size(neighbor.contained_elem_count_) == (20,)
        @test size(neighbor.contained_elem_index_) == (20, 50)
        @test neighbor.neighbor_cell_count_ ==
              Ti[4, 6, 6, 6, 4, 6, 9, 9, 9, 6, 6, 9, 9, 9, 6, 4, 6, 6, 6, 4]
        @test size(neighbor.neighbor_cell_index_) == (20, 9)
    end
    @testset "Neighbor 3D" begin
        domain = Domain{Ti,Tf}(0.15, (0.0, 0.0, 0.0), (0.4, 0.5, 0.7))
        neighbor = Neighbor(CPU(), domain)
        periodic = Periodic3D{false,false,false}()
        apply!(periodic, domain, neighbor)
        @test size(neighbor.contained_elem_count_) == (24,)
        @test size(neighbor.contained_elem_index_) == (24, 50)
        @test neighbor.neighbor_cell_count_ == Ti[
            8,
            8,
            12,
            12,
            8,
            8,
            12,
            12,
            18,
            18,
            12,
            12,
            12,
            12,
            18,
            18,
            12,
            12,
            8,
            8,
            12,
            12,
            8,
            8,
        ]
        @test size(neighbor.neighbor_cell_index_) == (24, 27)
    end
end

@testset "Search" begin
    @testset "Search 2D" begin
        Ti = Int32
        Tf = Float32
        gap = 0.15
        domain = Domain{Ti,Tf}(gap, (0.1, 0.2), (0.9, 0.9))
        periodic = Periodic2D{false,false}()
        search = RecordDistance()
        device = EDevice{Ti,Tf,CPU}()

        nt = (
            x = 1,
            nx = 3,
            nr = 103,
            alive = 1,
            tag = 2,
            cellindex = 3,
            movable = 4,
            ncount = 5,
            nindex = 6,
        )
        err = Tf(1e-3)
        elems = E2Elems(device, 9, (53, 152))
        neighbor = Neighbor(CPU(), domain)
        apply!(periodic, domain, neighbor)

        x0, y0 = x1(domain)
        xy = @view dataf(elems)[:, 1:2]
        xy[1, :] .= [x0+err, y0+err]
        xy[2, :] .= [x0+gap/2-err, y0+err]
        xy[3, :] .= [x0+gap*3/2-err, y0+err]
        xy[4, :] .= [x0+err, y0+gap/2]
        xy[5, :] .= [x0+gap/2, y0+gap/2]
        xy[6, :] .= [x0+gap*3/2-err, y0+gap/2]
        xy[7, :] .= [x0+err, y0+gap-err]
        xy[8, :] .= [x0+gap/2, y0+gap-err]
        xy[9, :] .= [x0+gap*3/2-err, y0+gap-err]
        datai(elems)[:, nt.tag] .= 1
        datai(elems)[:, nt.alive] .= 1
        datai(elems)[:, nt.movable] .= 1

        @inline function criterion(@criterion_args())
            return radius(@criterion_args()) &&
                   (iElems[idx, nt.tag] == 1 && iElems[jdx, nt.tag] == 1)
        end
        @kernel function f1!(@elems_neighbor())
            idx::Ti = @index(Global)
            if iElems[idx, nt.alive] == 1
                locate!(domain, idx, nt, @elems_neighbor())
            end
        end
        @kernel function f2!(@elems_neighbor())
            idx::Ti = @index(Global)
            if iElems[idx, nt.alive] == 1
                search!(domain, idx, nt, periodic, search, criterion, @elems_neighbor())
            end
        end

        ker_f1! = f1!(CPU(), 4, 9)
        ker_f2! = f2!(CPU(), 4, 9)
        clean!(neighbor)
        ker_f1!(Data(elems, neighbor)..., ndrange = (9,))
        ker_f2!(Data(elems, neighbor)..., ndrange = (9,))

        @test datai(elems)[:, nt.ncount] == [4, 5, 3, 5, 6, 3, 4, 5, 3]
        res = [
            sort([2, 4, 5, 7]),
            sort([1, 4, 5, 8, 3]),
            sort([2, 6, 9]),
            sort([1, 2, 5, 7, 8]),
            sort([1, 2, 4, 7, 8, 6]),
            sort([5, 3, 9]),
            sort([1, 4, 5, 8]),
            sort([2, 4, 5, 7, 9]),
            sort([8, 3, 6]),
        ]
        for i = 1:9
            count = datai(elems)[i, nt.ncount]
            @test sort(datai(elems)[i, nt.nindex:(nt.nindex+count-1)]) == res[i]
        end
    end

    @testset "Search 3D" begin
        Ti = Int32
        Tf = Float32
        gap = 0.15
        domain = Domain{Ti,Tf}(gap, (0, 0, 0), (0.4, 0.5, 0.7))
        periodic = Periodic3D{false,false,false}()
        search = RecordIndex()
        device = EDevice{Ti,Tf,CPU}()

        nt = (x = 1, alive = 1, tag = 2, cellindex = 3, movable = 4, ncount = 5, nindex = 6)
        elems = E2Elems(device, length(domain), (30, 3))
        neighbor = Neighbor(CPU(), domain)
        apply!(periodic, domain, neighbor)

        datai(elems)[:, nt.tag] .= 1
        datai(elems)[:, nt.alive] .= 1
        datai(elems)[:, nt.movable] .= 1
        xyz = @views dataf(elems)[:, 1:3]

        domain2 = Domain{Ti,Tf}(0.1, (0, 0, 0), (0.2, 0.3, 0.4))
        for l = 1:length(domain2)
            i, j, k = l2cindex(domain2, l)
            xyz[l, :] .= ([i, j, k] .- 0.5) .* gaps(domain2)
        end

        @inline function criterion(@criterion_args())
            return radius(@criterion_args()) &&
                   (iElems[idx, nt.tag] == 1 && iElems[jdx, nt.tag] == 1)
        end

        @kernel function f1!(@elems_neighbor())
            idx::Ti = @index(Global)
            if iElems[idx, nt.alive] == 1
                locate!(domain, idx, nt, @elems_neighbor())
            end
        end

        @kernel function f2!(@elems_neighbor())
            idx::Ti = @index(Global)
            if iElems[idx, nt.alive] == 1
                search!(domain, idx, nt, periodic, search, criterion, @elems_neighbor())
            end
        end

        ker_f1! = f1!(CPU(), 4, 24)
        ker_f2! = f2!(CPU(), 4, 24)

        clean!(neighbor)
        ker_f1!(Data(elems, neighbor)..., ndrange = (24,))
        ker_f2!(Data(elems, neighbor)..., ndrange = (24,))

        datai(elems)[:, nt.ncount] ==
        [6, 6, 9, 9, 6, 6, 9, 9, 13, 13, 9, 9, 9, 9, 13, 13, 9, 9, 6, 6, 9, 9, 6, 6]
    end
end
