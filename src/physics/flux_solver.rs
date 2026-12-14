//! Axisymmetric flux, field recovery, and distributed-conductor inductance.
//!
//! Mesh values use row-major `(nr, nz)` ordering, with the z index varying fastest.

use core::f64::consts::TAU;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::sparse::linalg::lu::{LuRef, NumericLu, SymbolicLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, MatMut, Par};
use interpn::multicubic::rectilinear::MulticubicRectilinear;
use ndarray::{ArrayView2, ArrayViewMut2, Axis, Slice};
use rayon::prelude::*;

use super::circular_filament::vector_potential_circular_filament_scalar;
use super::gradshafranov::{DDX_CENTRAL, DDX_FWD, gs_operator_order4};
use crate::{MU_0, chunksize, macros::check_length};

/// Maximum relative deviation from the reference grid spacing.
const GRID_SPACING_TOLERANCE: f64 = 1e-6;

/// Reusable sparse LU factorization of the fourth-order Grad–Shafranov operator.
///
/// Construction allocates the factors. Subsequent solves reuse caller-provided RHS and workspace storage.
pub struct FluxSolver {
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f64>,
}

impl FluxSolver {
    /// Factor the operator on regular `(r, z)` grids in m, with at least 7 points per axis.
    /// Uses at most four workers from the current Rayon thread pool.
    ///
    /// # Errors
    /// * Grids are not finite, increasing, regular, or at positive radius.
    /// * Sparse assembly or factorization fails.
    pub fn new(grids: (&[f64], &[f64])) -> Result<Self, String> {
        Self::new_with_parallelism(grids, Par::rayon(0))
    }

    /// Factor as in [`Self::new`], with explicit faer parallelism capped at four workers.
    pub fn new_with_parallelism(grids: (&[f64], &[f64]), par: Par) -> Result<Self, String> {
        // Cap at four workers based on benchmarks of typical Grad–Shafranov flux-solve sizes.
        let par = if par.degree() > 4 { Par::rayon(4) } else { par };
        regular_grid(grids)?;
        let n = mesh_len(grids)?;
        let (vals, rows, cols) = gs_operator_order4(grids.0, grids.1);
        let triplets: Vec<_> = vals
            .into_iter()
            .zip(rows)
            .zip(cols)
            .map(|((value, row), col)| Triplet::new(row, col, value))
            .collect();
        let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets)
            .map_err(|err| format!("Failed to assemble flux operator: {err:?}"))?;
        let symbolic = factorize_symbolic_lu(matrix.symbolic(), Default::default())
            .map_err(|err| format!("Failed to analyze flux operator: {err:?}"))?;
        let mut numeric = NumericLu::new();
        let mut memory =
            MemBuffer::new(symbolic.factorize_numeric_lu_scratch::<f64>(par, Default::default()));
        symbolic
            .factorize_numeric_lu(
                &mut numeric,
                matrix.as_ref(),
                par,
                MemStack::new(&mut memory),
                Default::default(),
            )
            .map_err(|err| format!("Failed to factor flux operator: {err:?}"))?;
        Ok(Self { symbolic, numeric })
    }

    /// Number of mesh points, equal to the number of rows in each RHS.
    pub fn size(&self) -> usize {
        self.symbolic.nrows()
    }

    /// Workspace requirement for `nrhs` right-hand sides. Allocate once and reuse across solves.
    pub fn solve_scratch(&self, nrhs: usize) -> StackReq {
        self.symbolic.solve_in_place_scratch::<f64>(nrhs, Par::Seq)
    }

    /// Solve `Delta* psi = rhs` sequentially in place without allocation.
    ///
    /// * `rhs`: contiguous column-major `(nr*nz, nrhs)` storage; overwritten with flux in Wb.
    /// * `nrhs`: number of right-hand sides, one flattened mesh per column.
    /// * `scratch`: workspace satisfying [`Self::solve_scratch`].
    ///
    /// # Errors
    /// * The RHS length does not match the factorization and column count.
    /// * The workspace is too small.
    pub fn solve_in_place(
        &self,
        rhs: &mut [f64],
        nrhs: usize,
        scratch: &mut MemStack,
    ) -> Result<(), &'static str> {
        if self.size().checked_mul(nrhs) != Some(rhs.len()) {
            return Err("RHS length must match the flux operator and column count");
        }
        if !scratch.can_hold(self.solve_scratch(nrhs)) {
            return Err("Flux solve workspace is too small");
        }
        // These numeric and symbolic factors are constructed together.
        LuRef::new_unchecked(&self.symbolic, &self.numeric).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(rhs, self.size(), nrhs),
            Par::Seq,
            scratch,
        );
        Ok(())
    }
}

fn mesh_len(grids: (&[f64], &[f64])) -> Result<usize, &'static str> {
    grids
        .0
        .len()
        .checked_mul(grids.1.len())
        .ok_or("Mesh size overflow")
}

fn check_regular_spacing(grid: &[f64], step: f64) -> Result<(), &'static str> {
    if !step.is_finite() || step == 0.0 || grid.iter().any(|x| !x.is_finite()) {
        return Err("Grid spacing must be finite and nonzero");
    }
    if grid
        .windows(2)
        .any(|w| ((w[1] - w[0]) / step - 1.0).abs() >= GRID_SPACING_TOLERANCE)
    {
        return Err("This method is only implemented for a regular grid");
    }
    Ok(())
}

fn regular_grid(grids: (&[f64], &[f64])) -> Result<(f64, f64), &'static str> {
    let (r, z) = grids;
    if r.len() < 7 || z.len() < 7 {
        return Err("rgrid and zgrid must each have at least 7 points");
    }
    if r.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("rgrid must be finite and strictly positive");
    }
    if r.windows(2).any(|w| w[1] <= w[0]) {
        return Err("rgrid must be strictly increasing");
    }
    if z.windows(2).any(|w| w[1] <= w[0]) {
        return Err("zgrid must be strictly increasing");
    }
    let dr = (r[r.len() - 1] - r[0]) / (r.len() - 1) as f64;
    let dz = (z[z.len() - 1] - z[0]) / (z.len() - 1) as f64;
    check_regular_spacing(r, dr).map_err(|_| "rgrid must be regular")?;
    check_regular_spacing(z, dz).map_err(|_| "zgrid must be regular")?;
    Ok((dr, dz))
}

fn check_rhs(
    grids: (&[f64], &[f64]),
    current_density: &[f64],
    source_filaments: &mut [(f64, f64, f64)],
    out: &[f64],
) -> Result<usize, &'static str> {
    let (dr, dz) = regular_grid(grids)?;
    let n = mesh_len(grids)?;
    check_length!(n, current_density, out);
    let nz = grids.1.len();
    let mut nsources = 0;
    for (index, current) in current_density.iter().enumerate() {
        if *current != 0.0 {
            if index < nz || index >= n - nz || index % nz == 0 || index % nz == nz - 1 {
                return Err("current_density must be zero on the finite-difference boundary");
            }
            *source_filaments
                .get_mut(nsources)
                .ok_or("Source-filament workspace is too small")? =
                (grids.0[index / nz], grids.1[index % nz], dr * dz * current);
            nsources += 1;
        }
    }
    Ok(nsources)
}

fn flux_rhs_value(
    grids: (&[f64], &[f64]),
    current_density: &[f64],
    source_filaments: &[(f64, f64, f64)],
    index: usize,
) -> f64 {
    let (r, z) = grids;
    let (i, j) = (index / z.len(), index % z.len());
    if i > 0 && i + 1 < r.len() && j > 0 && j + 1 < z.len() {
        return -TAU * MU_0 * r[i] * current_density[index];
    }
    let mut potential = 0.0;
    for &filament in source_filaments {
        potential += vector_potential_circular_filament_scalar(filament, (r[i], z[j]));
    }
    TAU * r[i] * potential
}

/// Build `-2 pi mu0 r Jtor` with circular-filament flux on the boundary, without allocation.
///
/// * `grids`: (m) regular increasing `(r, z)` axes, each with at least 7 points and positive radius.
/// * `current_density`: (A/m²) flattened `(nr, nz)` mesh; zero on the boundary.
/// * `source_filaments`: reusable workspace, at least one entry per nonzero current.
/// * `out`: overwritten RHS, same shape; interior in Wb/m² and boundary in Wb.
///
/// # Errors
/// * Invalid grids, mismatched lengths, nonzero boundary current, or insufficient workspace.
pub fn flux_rhs(
    grids: (&[f64], &[f64]),
    current_density: &[f64],
    source_filaments: &mut [(f64, f64, f64)],
    out: &mut [f64],
) -> Result<(), &'static str> {
    let nsources = check_rhs(grids, current_density, source_filaments, out)?;
    let sources = &source_filaments[..nsources];
    for (index, value) in out.iter_mut().enumerate() {
        *value = flux_rhs_value(grids, current_density, sources, index);
    }
    Ok(())
}

/// Parallel version of [`flux_rhs`], with the same inputs and output storage.
pub fn flux_rhs_par(
    grids: (&[f64], &[f64]),
    current_density: &[f64],
    source_filaments: &mut [(f64, f64, f64)],
    out: &mut [f64],
) -> Result<(), &'static str> {
    let nsources = check_rhs(grids, current_density, source_filaments, out)?;
    let sources = &source_filaments[..nsources];
    out.par_iter_mut().enumerate().for_each(|(index, value)| {
        *value = flux_rhs_value(grids, current_density, sources, index);
    });
    Ok(())
}

/// Sum `psi[target] = cell_area * sum(J[source] * table[source, target])` without allocation.
///
/// * `current_density`: (A/m²) flattened source mesh.
/// * `cell_area`: (m²) source-cell area.
/// * `tables`: (Wb/A) source-major rows, one output mesh per source cell.
/// * `out`: (Wb) overwritten output mesh. Its length sets the number of targets.
///
/// # Errors
/// * Table length differs from `current_density.len() * out.len()`.
pub fn sum_flux_tables(
    current_density: &[f64],
    cell_area: f64,
    tables: &[f64],
    out: &mut [f64],
) -> Result<(), &'static str> {
    let n = current_density
        .len()
        .checked_mul(out.len())
        .ok_or("Table size overflow")?;
    check_length!(n, tables);
    sum_table_chunk(current_density, cell_area, tables, out.len(), 0, out);
    Ok(())
}

/// Parallel version of [`sum_flux_tables`], split over disjoint output slices.
pub fn sum_flux_tables_par(
    current_density: &[f64],
    cell_area: f64,
    tables: &[f64],
    out: &mut [f64],
) -> Result<(), &'static str> {
    let nout = out.len();
    let n = current_density
        .len()
        .checked_mul(nout)
        .ok_or("Table size overflow")?;
    check_length!(n, tables);
    let chunk = chunksize(nout);
    out.par_chunks_mut(chunk).enumerate().for_each(|(i, out)| {
        sum_table_chunk(current_density, cell_area, tables, nout, i * chunk, out);
    });
    Ok(())
}

fn sum_table_chunk(
    current_density: &[f64],
    cell_area: f64,
    tables: &[f64],
    nout: usize,
    offset: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    let count = out.len();
    for (source, density) in current_density.iter().copied().enumerate() {
        let current = cell_area * density;
        let start = source * nout + offset;
        for (value, coefficient) in out.iter_mut().zip(&tables[start..start + count]) {
            *value += current * coefficient;
        }
    }
}

/// Fourth-order gradient on a regular rectangular mesh, without allocation.
///
/// * `values`: flattened `(nx, ny)` mesh.
/// * `grids`: coordinate axes, at least 6 points each; increasing or decreasing.
/// * `out`: overwritten `(df/dx, df/dy)` arrays, each the same length as `values`.
///
/// # Errors
/// * Grid dimensions are too short, spacing is not regular, or lengths differ.
pub fn gradient_order4(
    values: &[f64],
    grids: (&[f64], &[f64]),
    out: (&mut [f64], &mut [f64]),
) -> Result<(), &'static str> {
    let (nx, ny) = (grids.0.len(), grids.1.len());
    if nx < 6 || ny < 6 {
        return Err("gradient_order4 requires each grid dimension to have at least 6 points");
    }
    let n = mesh_len(grids)?;
    check_length!(n, values, out.0, out.1);
    let dx = grids.0[1] - grids.0[0];
    let dy = grids.1[1] - grids.1[0];
    check_regular_spacing(grids.0, dx)?;
    check_regular_spacing(grids.1, dy)?;
    let values = ArrayView2::from_shape((nx, ny), values).unwrap();
    for (axis, (step, output)) in [(dx, out.0), (dy, out.1)].into_iter().enumerate() {
        let axis = Axis(axis);
        let count = values.len_of(axis) as isize;
        let mut output = ArrayViewMut2::from_shape((nx, ny), output).unwrap();
        output.fill(0.0);
        // Forward, central, and backward stencils cover disjoint regions of each axis.
        for (start, end, direction, stencil) in [
            (0, 2, 1, &DDX_FWD[..]),
            (2, count - 2, 1, &DDX_CENTRAL[..]),
            (count - 2, count, -1, &DDX_FWD[..]),
        ] {
            let mut region = output.slice_axis_mut(axis, Slice::from(start..end));
            for &(offset, weight) in stencil {
                let shift = direction * offset;
                let source = values.slice_axis(axis, Slice::from(start + shift..end + shift));
                region.scaled_add(direction as f64 * weight / step, &source);
            }
        }
    }
    Ok(())
}

/// Recover `Br = -dpsi/dz / (2 pi r)` and `Bz = dpsi/dr / (2 pi r)` without allocation.
///
/// * `psi`: (Wb) flattened `(nr, nz)` total poloidal flux.
/// * `grids`: (m) regular `(r, z)` axes, at least 6 points each; radii must be positive.
/// * `out`: (T) overwritten `(Br, Bz)` meshes, the same length as `psi`.
///
/// # Errors
/// * Invalid gradient inputs or non-positive radii.
pub fn calc_flux_density_from_flux(
    psi: &[f64],
    grids: (&[f64], &[f64]),
    out: (&mut [f64], &mut [f64]),
) -> Result<(), &'static str> {
    if grids.0.iter().any(|r| *r <= 0.0) {
        return Err("rmesh must be strictly positive");
    }
    gradient_order4(psi, grids, (&mut *out.1, &mut *out.0))?;
    for (field, sign) in [(out.0, -1.0), (out.1, 1.0)] {
        let mut field = ArrayViewMut2::from_shape((grids.0.len(), grids.1.len()), field).unwrap();
        for (mut row, r) in field.rows_mut().into_iter().zip(grids.0) {
            row *= sign / (TAU * r);
        }
    }
    Ok(())
}

/// Distributed-conductor inductance: `Li = integral(Bp² dV) / (mu0 I²)`, `Le = mean_edge(psi) / I`.
///
/// The edge mean weights each segment's starting flux by its length. Interpolation uses interpn's
/// multicubic rectilinear method with linear extrapolation. No heap allocation is required.
///
/// * `current`: (A) total signed toroidal current.
/// * `grid`: (m) increasing `(r, z)` axes, at least 4 points each.
/// * `mesh`: (m) flattened `(r, z)` coordinate meshes, shape `(nr, nz)`.
/// * `b_part`: (T) flattened `(Br, Bz)` fields from this conductor.
/// * `psi_part`: (Wb) flattened flux from this conductor.
/// * `mask`: dimensionless conductor-volume weights, shape `(nr, nz)`.
/// * `edge_path`: (m) closed `(r, z)` path, with the endpoint repeated.
/// * Returns: (H) `(total, internal, external)` inductance.
///
/// # Errors
/// * Mesh or path lengths differ, or interpolation inputs are invalid.
pub fn self_inductance_distributed_axisymmetric_conductor(
    current: f64,
    grid: (&[f64], &[f64]),
    mesh: (&[f64], &[f64]),
    b_part: (&[f64], &[f64]),
    psi_part: &[f64],
    mask: &[f64],
    edge_path: (&[f64], &[f64]),
) -> Result<(f64, f64, f64), &'static str> {
    let n = mesh_len(grid)?;
    check_length!(n, mesh.0, mesh.1, b_part.0, b_part.1, psi_part, mask);
    check_length!(edge_path.0.len(), edge_path.1);
    let grids = [grid.0, grid.1];
    let interpolator = MulticubicRectilinear::new(&grids, psi_part, true)?;
    let (nr, nz) = (grid.0.len(), grid.1.len());
    let mut energy_integral = 0.0;
    for index in 0..n {
        let (i, j) = (index / nz, index % nz);
        let rstart = i.min(nr - 2) * nz + j;
        let zstart = i * nz + j.min(nz - 2);
        let dr = mesh.0[rstart + nz] - mesh.0[rstart];
        let dz = mesh.1[zstart + 1] - mesh.1[zstart];
        let volume = TAU * mesh.0[index] * dr * dz;
        energy_integral +=
            (b_part.0[index].powi(2) + b_part.1[index].powi(2)) * volume * mask[index];
    }
    let internal = energy_integral / (MU_0 * current.powi(2));
    let mut edge_flux = 0.0;
    let mut edge_length = 0.0;
    for (r, z) in edge_path.0.windows(2).zip(edge_path.1.windows(2)) {
        let length = ((r[1] - r[0]).powi(2) + (z[1] - z[0]).powi(2)).sqrt();
        edge_flux += length * interpolator.interp_one([r[0], z[0]])?;
        edge_length += length;
    }
    let external = edge_flux / edge_length / current;
    Ok((internal + external, internal, external))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusable_lu_solves_multiple_rhs_without_replacing_workspace() {
        let r: Vec<_> = (0..7).map(|i| 0.5 + i as f64 * 0.1).collect();
        let z: Vec<_> = (0..9).map(|j| -0.4 + j as f64 * 0.1).collect();
        let n = r.len() * z.len();
        let solver = FluxSolver::new((&r, &z)).unwrap();
        let mut memory = MemBuffer::new(solver.solve_scratch(2));
        let mut rhs = vec![0.0; 2 * n];
        // Delta*(r^4 + z^3) = 8r^2 + 6z. Boundary rows impose the flux itself.
        for scale in [1.0, -3.0] {
            for col in 0..2 {
                let scale = scale * (col + 1) as f64;
                for i in 0..r.len() {
                    for j in 0..z.len() {
                        rhs[col * n + i * z.len() + j] = scale
                            * if i == 0 || i == r.len() - 1 || j == 0 || j == z.len() - 1 {
                                r[i].powi(4) + z[j].powi(3)
                            } else {
                                8.0 * r[i].powi(2) + 6.0 * z[j]
                            };
                    }
                }
            }
            solver
                .solve_in_place(&mut rhs, 2, MemStack::new(&mut memory))
                .unwrap();
            for col in 0..2 {
                for i in 0..r.len() {
                    for j in 0..z.len() {
                        let expected = scale * (col + 1) as f64 * (r[i].powi(4) + z[j].powi(3));
                        assert!((rhs[col * n + i * z.len() + j] - expected).abs() < 1e-11);
                    }
                }
            }
        }
        let mut empty = MemBuffer::new(StackReq::empty());
        assert!(
            solver
                .solve_in_place(&mut rhs, 2, MemStack::new(&mut empty))
                .is_err()
        );
    }

    #[test]
    fn fourth_order_derivatives_include_boundary_stencils_and_overwrite_outputs() {
        let r: Vec<_> = (0..6).map(|i| 0.5 + i as f64 * 0.1).collect();
        // A decreasing z axis checks the stencil signs in both grid directions.
        let z: Vec<_> = (0..8).rev().map(|j| -0.3 + j as f64 * 0.1).collect();
        let values: Vec<_> = r
            .iter()
            .flat_map(|r| z.iter().map(move |z| r.powi(4) * z.powi(3) + r * z.powi(2)))
            .collect();
        let (mut dx, mut dy) = (vec![f64::NAN; values.len()], vec![f64::NAN; values.len()]);
        gradient_order4(&values, (&r, &z), (&mut dx, &mut dy)).unwrap();
        // Mixed powers check that each axis uses the correct rows and columns.
        for k in 0..values.len() {
            let (r, z) = (r[k / z.len()], z[k % z.len()]);
            assert!((dx[k] - (4.0 * r.powi(3) * z.powi(3) + z.powi(2))).abs() < 1e-12);
            assert!((dy[k] - (3.0 * r.powi(4) * z.powi(2) + 2.0 * r * z)).abs() < 1e-12);
        }
        // Reuse derivative buffers for Br and Bz from the same analytic flux.
        calc_flux_density_from_flux(&values, (&r, &z), (&mut dx, &mut dy)).unwrap();
        for k in 0..values.len() {
            let (r, z) = (r[k / z.len()], z[k % z.len()]);
            assert!(
                (dx[k] + (3.0 * r.powi(4) * z.powi(2) + 2.0 * r * z) / (TAU * r)).abs() < 1e-12
            );
            assert!((dy[k] - (4.0 * r.powi(3) * z.powi(3) + z.powi(2)) / (TAU * r)).abs() < 1e-12);
        }
    }

    #[test]
    fn table_sums_match_signed_contraction_and_reuse_outputs() {
        let current_density = [2.0, -3.0, 0.0];
        let tables = [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5, 8.0, 7.0, 6.0, 5.0];
        let (mut serial, mut parallel) = ([f64::NAN; 4], [f64::NAN; 4]);
        sum_flux_tables(&current_density, 0.25, &tables, &mut serial).unwrap();
        sum_flux_tables_par(&current_density, 0.25, &tables, &mut parallel).unwrap();
        assert_eq!(serial, [0.125, -0.125, -0.375, -0.625]);
        assert_eq!(serial, parallel);
        sum_flux_tables(&[0.0; 3], 0.25, &tables, &mut serial).unwrap();
        assert_eq!(serial, [0.0; 4]);
        assert!(sum_flux_tables(&current_density, 0.25, &tables[..11], &mut serial).is_err());
    }

    #[test]
    fn rhs_boundaries_and_zero_current_agree_in_serial_and_parallel() {
        let r: Vec<_> = (0..7).map(|i| 0.5 + i as f64 * 0.1).collect();
        let z: Vec<_> = (0..8).map(|j| -0.3 + j as f64 * 0.1).collect();
        let mut density = vec![0.0; r.len() * z.len()];
        let source = 3 * z.len() + 4;
        density[source] = -2.0;
        let mut sources = [(0.0, 0.0, 0.0); 1];
        let (mut serial, mut parallel) = (vec![0.0; density.len()], vec![0.0; density.len()]);
        assert!(flux_rhs((&r, &z), &density, &mut [], &mut serial).is_err());
        flux_rhs((&r, &z), &density, &mut sources, &mut serial).unwrap();
        flux_rhs_par((&r, &z), &density, &mut sources, &mut parallel).unwrap();
        assert_eq!(serial, parallel);
        assert!((serial[source] - 2.0 * TAU * MU_0 * r[3]).abs() < 1e-20);
        assert!(serial[0] < 0.0);
        density.fill(0.0);
        // Workspace is required only for nonzero sources.
        flux_rhs((&r, &z), &density, &mut [], &mut serial).unwrap();
        assert!(serial.iter().all(|x| *x == 0.0));
        density[0] = 1.0;
        assert!(flux_rhs((&r, &z), &density, &mut sources, &mut serial).is_err());
    }

    #[test]
    fn distributed_inductance_uses_nonuniform_cell_volume_and_edge_weights() {
        let r = [0.5, 0.7, 1.0, 1.4];
        let z = [-0.6, -0.2, 0.1, 0.5];
        let rm: Vec<_> = r.iter().flat_map(|r| [*r; 4]).collect();
        let zm = z.repeat(4);
        let psi: Vec<_> = rm.iter().zip(&zm).map(|(r, z)| -2.0 * (r + z)).collect();
        let mut mask = [0.0; 16];
        mask[5] = 0.5;
        let edge_r = [0.7, 1.0, 1.0, 0.7, 0.7];
        let edge_z = [-0.2, -0.2, 0.1, 0.1, -0.2];
        let (total, internal, external) = self_inductance_distributed_axisymmetric_conductor(
            -2.0,
            (&r, &z),
            (&rm, &zm),
            (&[2.0; 16], &[-3.0; 16]),
            &psi,
            &mask,
            (&edge_r, &edge_z),
        )
        .unwrap();
        // One half-weighted cell contains magnetic energy. The contour is a square.
        let expected_internal = 13.0 * TAU * 0.7 * 0.3 * 0.3 * 0.5 / (MU_0 * 4.0);
        assert!((internal / expected_internal - 1.0).abs() < 1e-14);
        assert!((external - 0.8).abs() < 1e-14);
        assert_eq!(total, internal + external);
    }
}
