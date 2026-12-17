# ADIOS BP round-trip I/O for Snapshot0D / Snapshot2D.
#
# WINDOWS GUARD: the guard is an `if` inside the body, NOT a `skip=` keyword.
# TestItemRunner's detector accepts ONLY `tags`, `default_imports` and `setup`; any
# other keyword aborts the ENTIRE suite at discovery time. (`skip=` is ReTestItems-only.)

@testitem "ADIOS I/O Round-trip" begin
    if Sys.iswindows()
        @warn "Skipping ADIOS I/O tests on Windows due to known compatibility issues"
    else

        @testset "Snapshot0D ADIOS Round-trip" begin
            @testset "Basic Snapshot0D Round-trip" begin
                # Create a test Snapshot0D with realistic plasma parameters
                original_snap = Snapshot0D{Float64}()
                snap2 = Snapshot0D{Float64}()

                original_snap.ne = 1.5e19
                original_snap.Te_eV = 5.5
                original_snap.step = 100

                # original_snap = deepcopy(RP.diagnostics.snaps0D[1])  # Use the first snapshot as a template
                # Test round-trip through ADIOS BP format
                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap0d.bp")

                    # Write to ADIOS BP file
                    @test_nowarn write_to_adiosBP!(bp_file, [original_snap])
                    @test isdir(bp_file)

                    # Read back using new optimized function
                    restored_snaps = adiosBP_to_snap0D(bp_file)

                    # Should get back exactly one snapshot
                    @test length(restored_snaps) == 1
                    restored_snap = restored_snaps[1]

                    # Test equality using isequal (NaN-safe)
                    @test isequal(original_snap, restored_snap)

                    # Test approximate equality as well
                    @test isapprox(original_snap, restored_snap; nans = true)

                    # Test individual fields for detailed verification
                    @test original_snap.ne == restored_snap.ne
                    @test original_snap.Te_eV == restored_snap.Te_eV
                    @test original_snap.Ti_eV == restored_snap.Ti_eV
                    @test original_snap.step == restored_snap.step
                    @test original_snap.time_s == restored_snap.time_s
                    @test original_snap.dt == restored_snap.dt

                    # Test dictionary equality
                    @test isequal(original_snap.CFL, restored_snap.CFL)

                    # Test array equality
                    @test isequal(original_snap.coils_I, restored_snap.coils_I)
                end
            end

            @testset "Snapshot0D with NaN values" begin
                # Test with NaN values to ensure proper handling
                original_snap = Snapshot0D{Float64}()
                original_snap.ne = 1.2e19
                original_snap.Te_eV = NaN          # NaN temperature
                original_snap.Ti_eV = 1.5
                original_snap.step = 500
                original_snap.time_s = 0.01

                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap0d_nan.bp")

                    @test_nowarn write_to_adiosBP!(bp_file, [original_snap])
                    restored_snaps = adiosBP_to_snap0D(bp_file)

                    @test length(restored_snaps) == 1
                    restored_snap = restored_snaps[1]

                    # Use isequal for NaN-safe comparison
                    @test isequal(original_snap, restored_snap)

                    # Verify NaN handling specifically
                    @test isnan(restored_snap.Te_eV)
                    @test original_snap.ne == restored_snap.ne
                    @test original_snap.Ti_eV == restored_snap.Ti_eV
                end
            end

            @testset "Multiple Snapshot0D time series" begin
                # Create a time series of snapshots
                original_snaps = Snapshot0D{Float64}[]
                for i in 1:5
                    snap = Snapshot0D{Float64}()
                    snap.ne = 1.0e19 + i * 0.1e19
                    snap.Te_eV = 5.0 + i * 0.5
                    snap.Ti_eV = 2.0 + i * 0.2
                    snap.step = i * 100
                    snap.time_s = i * 0.005
                    push!(original_snaps, snap)
                end

                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap0d_series.bp")

                    @test_nowarn write_to_adiosBP!(bp_file, original_snaps)
                    restored_snaps = adiosBP_to_snap0D(bp_file)

                    @test length(restored_snaps) == 5

                    # Test each snapshot in the series
                    for i in 1:5
                        @test isequal(original_snaps[i], restored_snaps[i])
                    end
                end
            end
        end

        @testset "Snapshot2D ADIOS Round-trip" begin
            @testset "Basic Snapshot2D Round-trip" begin
                # Create a test Snapshot2D with realistic 2D plasma data
                dims_RZ = (12, 16)  # Small grid for testing
                original_snap = Snapshot2D{Float64}(dims_RZ = dims_RZ)

                # Fill with realistic plasma profiles
                R_axis, Z_axis = size(original_snap.ne)
                for i in 1:R_axis, j in 1:Z_axis
                    # Create radial profiles (higher density/temperature in center)
                    r_norm = sqrt((i - R_axis / 2)^2 + (j - Z_axis / 2)^2) / (R_axis / 2)
                    profile_factor = exp(-r_norm^2 * 2)  # Gaussian-like profile

                    original_snap.ne[i, j] = 2.0e19 * profile_factor
                    original_snap.Te_eV[i, j] = 10.0 * profile_factor + 1.0  # Core: 11 eV, edge: 1 eV
                    original_snap.Ti_eV[i, j] = 8.0 * profile_factor + 0.5   # Core: 8.5 eV, edge: 0.5 eV
                end

                # Set scalar fields
                original_snap.step = 2000
                original_snap.time_s = 0.05
                original_snap.dt = 2.5e-5


                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap2d.bp")

                    # Write to ADIOS BP file
                    @test_nowarn write_to_adiosBP!(bp_file, [original_snap])
                    @test isdir(bp_file)

                    # Read back using new optimized function
                    restored_snaps = adiosBP_to_snap2D(bp_file)

                    # Should get back exactly one snapshot
                    @test length(restored_snaps) == 1
                    restored_snap = restored_snaps[1]

                    # Test equality using isequal (NaN-safe)
                    @test isequal(original_snap, restored_snap)

                    # Test approximate equality
                    @test isapprox(original_snap, restored_snap)

                    # Test matrix dimensions
                    @test size(original_snap.ne) == size(restored_snap.ne)
                    @test size(original_snap.Te_eV) == size(restored_snap.Te_eV)

                    # Test scalar fields
                    @test original_snap.step == restored_snap.step
                    @test original_snap.time_s == restored_snap.time_s
                    @test original_snap.dt == restored_snap.dt

                    # Test some specific matrix elements
                    @test original_snap.ne[1, 1] == restored_snap.ne[1, 1]
                    @test original_snap.ne[6, 8] == restored_snap.ne[6, 8]
                    @test original_snap.Te_eV[3, 4] == restored_snap.Te_eV[3, 4]

                end
            end

            @testset "Snapshot2D with NaN and special values" begin
                dims_RZ = (8, 10)
                original_snap = Snapshot2D{Float64}(dims_RZ = dims_RZ)

                # Fill most with normal values
                fill!(original_snap.ne, 1.5e19)
                fill!(original_snap.Te_eV, 5.0)

                # Add some special values
                original_snap.ne[1, 1] = NaN
                original_snap.Te_eV[2, 2] = Inf
                original_snap.Ti_eV[3, 3] = -Inf

                original_snap.step = 1500
                original_snap.time_s = 0.03

                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap2d_special.bp")

                    @test_nowarn write_to_adiosBP!(bp_file, [original_snap])
                    restored_snaps = adiosBP_to_snap2D(bp_file)

                    @test length(restored_snaps) == 1
                    restored_snap = restored_snaps[1]

                    # Use isequal for NaN-safe comparison
                    @test isequal(original_snap, restored_snap)

                    # Verify special values specifically
                    @test isnan(restored_snap.ne[1, 1])
                    @test isinf(restored_snap.Te_eV[2, 2]) && restored_snap.Te_eV[2, 2] > 0
                    @test isinf(restored_snap.Ti_eV[3, 3]) && restored_snap.Ti_eV[3, 3] < 0
                end
            end

            @testset "Multiple Snapshot2D time series" begin
                dims_RZ = (6, 8)
                original_snaps = Snapshot2D{Float64}[]

                for t in 1:3
                    snap = Snapshot2D{Float64}(dims_RZ = dims_RZ)

                    # Create time-evolving profiles
                    for i in 1:dims_RZ[1], j in 1:dims_RZ[2]
                        snap.ne[i, j] = 1.0e19 * (1.0 + 0.1 * t)
                        snap.Te_eV[i, j] = 5.0 + t * 0.5
                    end

                    snap.step = t * 500
                    snap.time_s = t * 0.01

                    push!(original_snaps, snap)
                end

                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_snap2d_series.bp")

                    @test_nowarn write_to_adiosBP!(bp_file, original_snaps)
                    restored_snaps = adiosBP_to_snap2D(bp_file)

                    @test length(restored_snaps) == 3

                    # Test each snapshot in the series
                    for t in 1:3
                        @test isequal(original_snaps[t], restored_snaps[t])
                    end
                end
            end
        end


        @testset "Non-existent file handling" begin
            # Test error handling for non-existent files.
            # The path is deliberately relative AND deliberately never created: these
            # calls are read-only and are expected to throw, so nothing is written to
            # the working directory.
            @test_throws Exception adiosBP_to_snap0D("non_existent_file.bp")
            @test_throws Exception adiosBP_to_snap2D("non_existent_file.bp")
        end

        @testset "Performance and Dictionary Filtering" begin


            @testset "Performance comparison hint" begin
                # This test doesn't actually measure performance, but documents
                # the expected behavior for future performance testing
                dims_RZ = (20, 25)  # Larger grid
                snaps = Snapshot2D{Float64}[]

                for i in 1:10  # Multiple time steps
                    snap = Snapshot2D{Float64}(dims_RZ = dims_RZ)
                    fill!(snap.ne, 1.0e19 + i * 0.1e19)
                    fill!(snap.Te_eV, 5.0 + i * 0.1)
                    snap.step = i * 100
                    push!(snaps, snap)
                end

                mktempdir() do tmpdir
                    bp_file = joinpath(tmpdir, "test_performance.bp")

                    # Write multiple snapshots
                    @test_nowarn write_to_adiosBP!(bp_file, snaps)

                    # Read back - should be fast with symbol-based access
                    @time restored_snaps = adiosBP_to_snap2D(bp_file)

                    @test length(restored_snaps) == 10
                    @test isequal(snaps, restored_snaps)
                end
            end
        end
    end
end

@testitem "write_to_adiosBP!: append = true adds one step per call, in order" begin
    if !Sys.iswindows()
        tmp = mktempdir(; cleanup = false)
        bp = joinpath(tmp, "steps.bp")
        for k in 1:3
            s = Snapshot0D{Float64}()
            s.step = k
            s.ne = 1.0e15 * k
            write_to_adiosBP!(bp, [s]; append = k > 1)
        end
        snaps = adiosBP_to_snap0D(bp)
        @test length(snaps) == 3
        @test [s.step for s in snaps] == [1, 2, 3]
        @test [s.ne for s in snaps] ≈ [1.0e15, 2.0e15, 3.0e15]
        # Appending to a path that is not there yet is a first write.
        bp2 = joinpath(tmp, "fresh.bp")
        write_to_adiosBP!(bp2, [snaps[1]]; append = true)
        @test length(adiosBP_to_snap0D(bp2)) == 1
        # The default overwrites: the three-step file becomes a one-step file.
        write_to_adiosBP!(bp, [snaps[1]])
        @test length(adiosBP_to_snap0D(bp)) == 1
    end
end

@testitem "Snapshots reopen per write: manual calls append, initialize! starts over, no handle stays open" begin
    if !Sys.iswindows()
        config = SimulationConfig{Float64}(
            device_Name = "manual", NR = 8, NZ = 8, prefilled_gas_pressure = 1.0e-2, R0B0 = 1.0,
            dt = 1.0e-7, snap0D_Δt_s = 1.0, snap2D_Δt_s = 1.0,
        )
        # The parent does not exist yet: the writer must create it, as the eager open did.
        config.Output_path = joinpath(mktempdir(; cleanup = false), "not_yet_there")
        RP = RAPID{Float64}(config)
        initialize!(RP)
        @test !ispath(RP.snap2D_path)
        push!(RP.diagnostics.snaps2D, RAPID2D.measure_snap2D(RP))
        push!(RP.diagnostics.snaps0D, RAPID2D.measure_snap0D(RP))
        for k in 1:3
            RP.diagnostics.snaps2D[end].step = k
            write_latest_snap2D!(RP)
        end
        # Readable while RP is alive: nothing holds the file between writes.
        snaps = adiosBP_to_snap2D(RP.snap2D_path)
        @test length(snaps) == 3
        @test [s.step for s in snaps] == [1, 2, 3]
        # initialize! starts the file over (and empties the in-memory snapshot lists): the
        # previous run's files are moved aside under their last-write time right away, so
        # a run that dies before its first snapshot cannot leave the old file under its own
        # name, and nothing a rerun with the same path and prefix produces is ever deleted.
        initialize!(RP)
        @test !ispath(RP.snap2D_path)
        @test !ispath(RP.snap0D_path)
        outdir = dirname(RP.snap2D_path)
        archived = filter(n -> occursin(r"snap2D_\d{8}-\d{6}(_\d+)?\.bp$", n), readdir(outdir))
        @test length(archived) == 1
        @test length(adiosBP_to_snap2D(joinpath(outdir, archived[1]))) == 3
        @test count(n -> occursin(r"snap0D_\d{8}-\d{6}(_\d+)?\.bp$", n), readdir(outdir)) == 0  # never written
        push!(RP.diagnostics.snaps2D, RAPID2D.measure_snap2D(RP))
        push!(RP.diagnostics.snaps0D, RAPID2D.measure_snap0D(RP))
        write_latest_snap2D!(RP)
        @test length(adiosBP_to_snap2D(RP.snap2D_path)) == 1
        # Same contract for 0D.
        RP.diagnostics.snaps0D[end].step = 7
        write_latest_snap0D!(RP)
        write_latest_snap0D!(RP)
        @test length(adiosBP_to_snap0D(RP.snap0D_path)) == 2
        # No state beyond the path: a file that disappears mid-run is simply recreated.
        rm(RP.snap2D_path; recursive = true)
        write_latest_snap2D!(RP)
        @test length(adiosBP_to_snap2D(RP.snap2D_path)) == 1
        # A second initialize! archives again; the earlier archive is untouched.
        initialize!(RP)
        @test count(n -> occursin(r"snap2D_\d{8}-\d{6}(_\d+)?\.bp$", n), readdir(outdir)) == 2
        @test count(n -> occursin(r"snap0D_\d{8}-\d{6}(_\d+)?\.bp$", n), readdir(outdir)) == 1
        @test !(:AW_snap2D in fieldnames(typeof(RP)))
        @test !(:snap2D_started in fieldnames(typeof(RP)))
    end
end

@testitem "A length-1 vector field survives the round trip (one coil)" begin
    if !Sys.iswindows()
        # adios_load returns a (1, Nt) variable flattened to a vector over time; the reader
        # used to hand the scalar to a vector field, fail, and leave the default in place
        tmp = mktempdir(; cleanup = false)
        bp = joinpath(tmp, "one_coil.bp")
        for k in 1:3
            s = Snapshot0D{Float64}()
            s.step = k
            s.coils_I = [100.0 * k]
            s.coils_V_applied = [-1.5 * k]
            write_to_adiosBP!(bp, [s]; append = k > 1)
        end
        snaps = adiosBP_to_snap0D(bp)
        @test [s.coils_I for s in snaps] == [[100.0], [200.0], [300.0]]
        @test [s.coils_V_applied for s in snaps] == [[-1.5], [-3.0], [-4.5]]
        @test [s.step for s in snaps] == [1, 2, 3]              # scalars as before

        # two coils were already read correctly and stay so
        bp2 = joinpath(tmp, "two_coils.bp")
        s = Snapshot0D{Float64}()
        s.coils_I = [1.0, 2.0]
        write_to_adiosBP!(bp2, [s])
        @test adiosBP_to_snap0D(bp2)[1].coils_I == [1.0, 2.0]
    end
end

@testitem "write_to_adiosBP!: a Bool, which ADIOS2 has no type for, is written as 0 or 1" begin
    using RAPID2D: write_to_adiosBP!, adios_load

    struct NestedChoice
        on::Bool
        off::Bool
        x::Float64
    end
    mktempdir() do dir
        bp = joinpath(dir, "choice.bp")
        write_to_adiosBP!(bp, (; a = NestedChoice(true, false, 2.5)))
        d = adios_load(bp)
        @test only(d["a/on"]) == 1 && only(d["a/off"]) == 0 && only(d["a/x"]) == 2.5
    end
end
