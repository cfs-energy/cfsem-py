# Changelog

## 14.2.0 2026-12-15

* Rust
    * Clean up and simplify pyo3 bindings
    * Add a reusable faer sparse LU flux solver, flux-table summation, fourth-order field recovery, and distributed-conductor inductance with interpn interpolation.
    * Accept contiguous slices and caller-provided output buffers and solve workspace.
* Python
    * The flux, field-recovery, and distributed-conductor inductance bindings accept real NumPy arrays directly.
      Complex inputs raise `TypeError` in these functions and in `gradient_order4`.
    * Add `sum_flux_tables` for precomputed source-cell flux responses.
    * Keep Python `interpn` as a test dependency; interpolation at runtime uses Rust.
    * Rust validation now raises `ValueError` for invalid grids in `flux_solver` and `solve_flux_axisymmetric`.
      Grid size and spacing errors in `gradient_order4` and `calc_flux_density_from_flux` use the same exception.
      Nonzero boundary current in `solve_flux_axisymmetric` also raises `ValueError`.

## 14.1.0 2026-11-19

* Rust
    * Publish the building blocks for downstream `HierarchicalKernel` implementations: `UniformTriangle` (exact uniform-triangle potential, with a new `normal()` accessor) and the cached-triangle field helpers `triangle_{vector_potential,flux_density}_exact` and `_bases_exact` from `boundary_element`, and `one_shot_vec3`, `geometric_accept_far`, the tree, evaluator and kernel-trait items re-exported from `hierarchical`
    * Evaluate each uniform-triangle edge integral `asinh(a) - asinh(b)` with a single `ln_1p`; the exact triangle potential and its gradient evaluate 30 to 40 percent faster, and boundary-element vector potential, flux density and inductance change by a few rounding units

## 14.0.1 — 2026-09-03

* Extend Python compatibility to 3.14 and include it in the test matrix.
* Build ABI3 wheels with Python 3.14; retain the 14.0.0 numerical implementation.

## 14.0.0 2026-09-28

Upgrade circular filament calcs to be faster, more robust, and increase functionality.
Adds finite-wire-radius circular filament calcs, resolves on-axis singularity,
supports arbitrary location and orientation for circular filament cartesian-frame calcs,
and expands domain of circular filament functions to include the left half plane.

* Rust
    * Add scalar, vector, and parallel Cartesian circular-filament vector potential with per-source centers, normals, and wire radii
    * !Cartesian circular-filament B-field and body-force calculations now take per-source Cartesian centers and normals
    * !Require per-source `wire_radius` in circular-filament calcs
        * Both polar and cartesian variants; flux, vector potential, flux density, body force density
    * Add _finite_radius near-field circular filament calc variants using Hurwitz formula
    * Blend circular fields to the ideal-loop field between 1.5 and 3 wire radii from the centerline
    * Resolve on-axis singularity for circular filament B-field
        * Use a Landen-transformed elliptic formula on and off the axis, retaining the small radial field without a cutoff
        * Expose the scalar `flux_density_circular_filament_on_axis` calculation
    * Support negative filament radius and negative observation point radius for circular filaments
        * Combined with the elimination of singularities, this expands the circular filament methods to an unbounded and singularity-free domain when wire radius is nonzero.
    * Implement ellipd function for stable evaluation of the normalized elliptic difference `(K-E)/m`
    * Reformulate circular filament A-field and B-field functions to use `ellipd` for improved performance and numerics
* Python
    * Add `vector_potential_circular_filament_cartesian` with the same pose inputs and optional wire radius as the Cartesian B-field API
    * !Replace `zfil` with required `loc` and `normal` component arrays in Cartesian circular-filament B-field and body-force functions
        * Normals are normalized internally; positive current follows the right-hand rule
    * Add optional per-source `wire_radius` to circular filament calcs; `None` defaults to zero radius
        * Include Cartesian B-field and circular-filament body force density; append the input after `par`
        * Non-breaking change; existing calls produce the same or better result

## 13.1.0 2026-08-27

* Python
    * Remove dep on pydantic-numpy to loosen numpy dep range
    * Loosen numpy dep requirement to >=1.23.5

## 13.0.0 2026-08-19

* Rust
    * Add near-field interaction map to hierarchical diagnostics outputs
    * !Add option for hierarchical evaluator to skip evaluating kernels for near-field, far-field, or both
    * !Update Rust one-shot hierarchical solver convenience functions for feature parity with Python ones
    * Add sparse inductance matrix for linear filaments using CSC interaction map
* Python
    * Plumb in bindings to new `skip` option and sparse inductance matrix

## 12.1.0 2026-08-17

* Rust
    * Add allocation-free `hyp2f1_scalar`, `hyp2f1`, and `hyp2f1_par` for fully complex parameters and arguments
* Python
    * Add a `complex128` array binding for `hyp2f1`

## 12.0.0 2026-08-11

* Rust
    * Fix BEM triangle inductance for touching and near high-aspect-ratio triangles with an exact uniform-triangle source potential
        * Near-field defers to fixed D5 target integration at subdivision depth 2
        * Bound near/self work at 28 exact-potential observations per directed pair
    * !Remove unused triangle-quadrature arguments from direct, mesh, mapping, and hierarchical B-field and vector potential APIs
    * Evaluate direct triangle vector potentials from the exact uniform-triangle potential, including finite values on triangle interiors, edges, and vertices
    * Evaluate direct triangle B fields from the analytic potential gradient and define as zero directly on the surface
        * Protects zero self-force per Newton's third law
* Python
    * Add an absolute aspect-67 annular stored-energy regression test
    * !Remove `quad` from triangle-mesh direct, mapping, and hierarchical B-field and vector potential functions

## 11.2.0 2026-07-02

* Rust - 2D FEM stress solver
    * Add chunked parallelism for matrix-free solution recovery

## 11.1.0 2026-06-30

* Rust
    * Reject non-convex or degenerate quadrilaterals in the structural 2D FEM
* Python
    * `assemble_structural_2d` now raises on a degenerate rest mesh, and `Structural2DFEMModel.solve` now raises when the recovered displacement inverts an element, so stress and strain are never recovered from a folded mesh.

## 11.0.0 2026-06-24

* Rust
    * !Consolidate math helper functions and use consistent array argument format
    * !Update filament, dipole, and boundary-element kernel functions and their dependencies to be generic over float type
    * !Remove Python 3.9 support
    * Improve parallel chunking by using lazy-static physical CPU count
    * Implement single-source-tree Barnes-Hut system under `hierarchical` module
    * Implement tree kernels for filaments, dipoles, and boundary-element mesh
    * Add hierarchical linear-filament and dipole benchmarks
    * Add mesh and triangle helper utilities used by hierarchical boundary-element calculations
    * Fix parallel chunk-size heuristic for single-core systems
    * Return centerline points from `filament_helix_path` when helix offset is near zero
    * Forbid unsafe Rust code at the crate level
    * Fix rustdoc lints
    * Rescale Dunavant triangle quadrature weights to sum to 1.0 instead of 0.5 and update downstream calcs for this change
* Python
    * Add bindings to new hierarchical solver methods
    * Add full Python extension type stubs
    * Add hierarchical field comparison GUI example
    * Add hierarchical linear-filament self-field convergence example
    * Add tests for hierarchical solver bindings and zero-offset helix paths
    * Reorganize Python API docs by geometry type instead of field type
    * Add hierarchical result types to Python docs
    * Add hierarchical functions and diagnostics result types to public exports
    * Add `MU_0` and `inductance_matrix_axisymmetric_coaxial_rectangular_coils` to public exports
    * Correct wrapper type hints for sparse triplets and circular-to-linear mutual inductance
    * Use ty instead of pyright

## 10.0.0 2026-06-09

* Rust
    * 2D FEM solver
        * !Remove f32 and iterative solve support
            * Field testing showed only ~25% speedup for each on a problem with >1M elements
            * This is not enough to justify the complexity and maintenance overhead
        * !Replace quadrature-specific recovery path with arbitrary-point interface
        * Add matrix-free operator interface for loads and recovery alongside sparse matrix operators
            * Use common row producer for loads operators that don't require reduction permutation
                * Matrix-free: consume row into matrix-vector product immediately
                * Sparse matrix: store row directly in CSR format
            * Use common kernels between matrix-free and sparse interfaces
* Python
    * !Update bindings for changed FEM API

## 9.1.0 2026-06-08

* Rust
    * 2D FEM solver
        * Build loads and recovery operators by row instead of via triplets to eliminate sorting overhead
        * Sort chunks of stiffness matrix triplets on each worker thread, then merge sorted chunks on root thread
        * Only export python operator copies if requested
        * Roughly 4x speedup overall
* Python
    * Update 2D FEM bindings for lazy cached properties

## 9.0.0 2026-06-05

* Rust
    * !Add thread-parallel stiffness matrix assembly for 2D FEM solver
    * Add direct/iterative solve selection for 2D FEM using BiCGSTAB with optional equilibration
    * Add optional iterative solve, equilibration, and preconditioning for 2D FEM solver
    * Run cargo-semver-checks during testing
* Python
    * Add bindings plumbing for iterative solver
    * Plumb parallel option into 2D FEM interface
    * Add 2D FEM solve diagnostics and BiCGSTAB options

## 8.3.0 2026-05-04

* Rust
    * Use Duffy transform integration method for near-field triangle B kernel to improve numerical behavior near singularity

## 8.2.0 2026-05-01

* Rust
    * Add stress operator on query points as standalone method
    * Remove unused dep on `branches`
    * Reduce boilerplate in bindings
    * Consolidate calculation of stress and strain operators
        * Use synthetic mesh query data for quadrature points
    * Consolidate validation and matrix scattering
* Python
    * Plumb new bindings
    * Deduplicate stress queries using new operator

## 8.1.0 2026-04-30

* Rust
    * Add quad mesh query interface for getting nearest nodes, faces, and elements
    * Add sparse operators for interpolation and stress/strain recovery on quad meshes using query result
* Python
    * Plumb new mesh inspection functions through bindings
    * Add element explorer example

## 8.0.0 2026-04-28

* Rust
    * !Replace triangle Gauss-Legendre quadrature point sets with Dunavant variants of order 1-4
* Python
    * Plumb new quadrature variants through bindings

## 7.0.0 2026-04-27

### Changed

* Rust
    * !Add single-point quadrature option for BEM triangles
        * Breaking change due to added enum variant
* Python
    * Plumb `gl1` single-point quad into bindings and tests

## 6.0.0 2026-04-24

### Changed

* Rust
    * !Generalize axisymmetric stress solver to cover both axisymmetric and plane-strain
    * !Rename items from "axisymmetric" to indicate more general usage
* Python
    * !Rename axisymmetric_fem module to fem2d
    * !Update FEM bindings to match changes to Rust backend
    * Add handling for explicit 9-point quad mesh input


## 5.4.0 2026-04-24

### Changed

* Rust
    * Update BEM current density basis sign and scale convention to be more standard

## 5.3.1 2026-04-23

### Changed

* Rust
    * Make `triangle_basis_current_densities` pub

## 5.3.0 2026-04-10

### Added

* Rust
    * Solenoid stress module with axisymmetric finite element system assembly
    * `mesh` submodules for quadrature rules and for each supported mesh and element type
    * Build python bindings with abi3-py310
    * Update rust dep versions
* Python
    * Bindings and examples for new axisymmetric FEM stress solver

### Changed

* Rust
    * Factor out quadrature rules and triangle mesh functions from BEM into mesh module
        * This is technically a breaking change, but documented here as a minor change because there are no direct users of the affected items yet
* Python
    * Fix docs build script

## 5.2.0 2026-04-01

### Added

* Rust
    * Add `point_source::current_element` module with element kernels shared between point-segment and boundary-element methods
    * Add `boundary_element` module with B-field, A-field, inductance, and traction force
    * Add minimal triangle mesh view interface in `mesh.rs` using nodes-and-indices storage
* Python
    * Add bindings for new BEM field methods as well as helpers for visualizing quadrature points and triangle surface current density
    * Add boundary element method to field_explorer example

### Changed

* Refactor point-segment calculations to extract B-field and A-field kernels to `current_element.rs`
    * These kernels are shared between `point_segment` and `boundary_element` modules, and will likely be used by a future finite element module as well.
    * These kernels include singularity-clamping that robustifies the point-segment B-field and A-field.
* Removed experimental mesh_filament module in favor of more rigorous boundary element method
    * Minor change because this was not part of the public API

## 5.1.0 2026-03-24

### Added

* Add `inductance_linear_filaments,_par` and `inductance_linear_filaments_matrix,_par` inductance functions with disjoint-filament APIs matching the ones used for B-field and A-field. 

## 5.0.0 2026-03-24

### Added

* Add interaction matrix output options for linear filament A-field and B-field
* Add discretization sensitivity check to linear filament self inductance test against Lyle's calc
* Add `loop_inductance.py` example comparing different methods of calculating the self-inductance of a loop

### Changed

* !Remove `point_segment::self_inductance_piecewise_linear_filaments`
    * This formula diverges slowly under increasing discretization due to 1/r singularity
* !Update `linear_filament::inductance_piecewise_linear_filaments` to use vector potential integral method
    * !Remove `self_inductance` flag which is no longer needed
    * !Add `wire_radius` input
    * Use finite-length, finite-radius vector potential method, which allows direct evaluation of self-field
    * Use 3-point quadrature for target integration to reduce error in coupling with long segments
* Update python API for linear filament A and B with defaults that set output shape to vector by default
    * Preserves default behavior -> not breaking for python API

## 4.0.1 2026-03-12

### Changed

* Update readme
* Update python docs
* Unmask saved figure during tests so that the figure is built for docs
* Update build_docs script
* Add lengthwise discretization slider to field explorer example

## 4.0.0 2026-03-03

### Added

* !Remove `flux_density_biot_savart` backwards-compatibility alias
* !Upgrade `flux_density_linear_filament`, `vector_potential_linear_filament`, and `body_force_density_linear_filament` functions
  * Now handle finite wire length and finite wire thickness analytically
  * New `wire_radius` input; A-field blends quandratically to a nonzero value at wire center, B-field blends linearly to zero
    * Both match ideal behavior of uniform current density cylinder
  * Old point-source segment formulations moved to `point_source::segment` module and available as `flux_density_point_segment` and `vector_potential_point_segment` functions
* Add `field_explorer.py` example with plots comparing linear filament and point-segment calcs
* Improve parallelism heuristics to use half of available parallelism as heuristic for physical cores
    * Prevents oversubscription on systems with hyperthreading
* Use x86-64-v3 reference CPU instead of manually listing instruction sets

## 3.1.0 2025-12-19

### Added

* Add method inductance_matrix_axisymmetric_coaxial_rectangular_coils to calculate inductance matrix for a set of coaxial coils with rectangular cross-section and prescribed current density per coil section

## 3.0.3 2025-11-06

### Changed

* Use ternary instead of or-defaulting for array defaults in dipole functions
    * Eliminates issue with ambiguous truthiness of arrays under some circumstances

## 3.0.2 2025-11-05

### Changed

* Use numpy borrow interface instead of manually borrowchecking numpy arrays

## 3.0.1 2025-11-05

### Changed

* Rust
    * Improve performance of dipole calcs
        * Now >1Gelem/s throughput including magnetized sphere fallback and nan clipping
    * Update benchmarks to use latest version of criterion
* Python
    * Use latest rust backend with improved dipole calc perf
    * Eliminate duplicate wheel builds during deployment
        * Maturin now builds for all supported python versions automatically in the same job;
          matrix on python versions is no longer necessary
        * Later, this can be further reduced to single wheels by building for a stable abi3 target
    * Remove support for python 3.9 (leaving long term support)

## 3.0.0 2025-10-29

### Added

* Rust
    * Add methods for vector potential of a dipole in `physics::point_source` and `python.rs` bindings
    * Add `physics::volumetric` module with methods for fields inside a uniformly magnetized sphere
    * Add `math::{clip_nan, switch_float}` functions for branchless-in-assembly float selection operations
* Python
    * Add `vector_potential_dipole` function
    * Add optional sphere radius input for dipole flux density

### Changed

* Rust
    * !Require sphere radius input for dipole flux density
    * Update dependencies
    * Use more codegen units and don't do LTO for debug builds
    * Use more mul_add in flux_circular_filament
    * Use multiplication instead of pow in dipole calcs
* Python
    * !Enable more instruction sets for x86 processors
    * Replace flatten() with ravel() everywhere to reduce copies

## 2.7.0 2025-10-15

### Added
* Add method for calculating self-inductance for coaxial collection of ideal circular filaments.

## 2.6.0 2025-10-15

Substantial performance improvement for `flux_density_linear_filament` Biot-Savart methods.
This also improves performance in calculations that use these methods, such as linear filament
body force density calcs.

### Added

* Rust
    * Add `dot3f` and `cross3f` 32-bit float variants

### Changed

* Rust
    * Use mixed-precision method for `flux_density_linear_filament_scalar`
    * High-dynamic-range part of the calc is still done using 64-bit floats
    * Low-dynamic-range part of the calc is now done using 32-bit floats
        * _All_ addition operations in 32-bit section are done using 
        fused multiply-add operations, usually chained to defer
        roundoff to final operation. As a result, total roundoff error
        accumulated in this section is minimal.
    * Return is upcast back to 64-bit float to support precise summation downstream
    * 1.4-2x speedup without any meaningful loss of precision
        * No change to unit test tolerances needed; unlike an all-32-bit implementation,
        this mixed-precision method passes all the same tests as the 64-bit-only method
* Python
    * Update dep versions
    * Use latest rust backend version, which includes 1.4-2x speedup for flux_density_linear_filament Biot-Savart calcs

## Earlier Versions

See archived changelogs for versions prior to 2.6.0.
