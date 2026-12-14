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
        let entries = rows.into_iter().zip(cols).zip(vals);
        let triplets: Vec<_> = entries
            .map(|((row, col), v)| Triplet::new(row, col, v))
            .collect();
        let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets)
            .map_err(|err| format!("Failed to assemble flux operator: {err:?}"))?;
        let symbolic = factorize_symbolic_lu(matrix.symbolic(), Default::default())
            .map_err(|err| format!("Failed to analyze flux operator: {err:?}"))?;
        let mut numeric = NumericLu::new();
        let params = Default::default();
        let mut memory = MemBuffer::new(symbolic.factorize_numeric_lu_scratch::<f64>(par, params));
        let stack = MemStack::new(&mut memory);
        symbolic
            .factorize_numeric_lu(&mut numeric, matrix.as_ref(), par, stack, params)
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
        let lu = LuRef::new_unchecked(&self.symbolic, &self.numeric);
        let rhs = MatMut::from_column_major_slice_mut(rhs, self.size(), nrhs);
        lu.solve_in_place_with_conj(Conj::No, rhs, Par::Seq, scratch);
        Ok(())
    }
}

fn mesh_len((r, z): (&[f64], &[f64])) -> Result<usize, &'static str> {
    r.len().checked_mul(z.len()).ok_or("Mesh size overflow")
}

fn check_regular_spacing(grid: &[f64], step: f64) -> Result<(), &'static str> {
    if !step.is_finite() || step == 0.0 || grid.iter().any(|x| !x.is_finite()) {
        return Err("Grid spacing must be finite and nonzero");
    }
    let irregular = |w: &[f64]| ((w[1] - w[0]) / step - 1.0).abs() >= GRID_SPACING_TOLERANCE;
    if grid.windows(2).any(irregular) {
        return Err("This method is only implemented for a regular grid");
    }
    Ok(())
}

fn regular_grid((r, z): (&[f64], &[f64])) -> Result<(f64, f64), &'static str> {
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

fn assemble_rhs(
    (r, z): (&[f64], &[f64]),
    density: &[f64],
    workspace: &mut [(f64, f64, f64)],
    out: &mut [f64],
    par: bool,
) -> Result<(), &'static str> {
    let (dr, dz) = regular_grid((r, z))?;
    let n = mesh_len((r, z))?;
    check_length!(n, density, out);
    let nz = z.len();
    let boundary = |k: usize| k < nz || k >= n - nz || k.is_multiple_of(nz) || k % nz == nz - 1;
    let mut count = 0;
    for (k, &j) in density.iter().enumerate() {
        if j != 0.0 {
            if boundary(k) {
                return Err("current_density must be zero on the finite-difference boundary");
            }
            let source = workspace
                .get_mut(count)
                .ok_or("Source-filament workspace is too small")?;
            *source = (r[k / nz], z[k % nz], dr * dz * j);
            count += 1;
        }
    }
    let sources = &workspace[..count];
    let fill = |(k, value): (usize, &mut f64)| {
        let radius = r[k / nz];
        *value = if boundary(k) {
            let obs = (radius, z[k % nz]);
            let potential = |&s| vector_potential_circular_filament_scalar(s, obs);
            TAU * radius * sources.iter().map(potential).sum::<f64>()
        } else {
            -TAU * MU_0 * radius * density[k]
        };
    };
    if par {
        out.par_iter_mut().enumerate().for_each(fill);
    } else {
        out.iter_mut().enumerate().for_each(fill);
    }
    Ok(())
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
    assemble_rhs(grids, current_density, source_filaments, out, false)
}

/// Parallel version of [`flux_rhs`], with the same inputs and output storage.
pub fn flux_rhs_par(
    grids: (&[f64], &[f64]),
    current_density: &[f64],
    source_filaments: &mut [(f64, f64, f64)],
    out: &mut [f64],
) -> Result<(), &'static str> {
    assemble_rhs(grids, current_density, source_filaments, out, true)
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
    let sum = table_chunk_sum(current_density, cell_area, tables, out.len())?;
    sum(0, out);
    Ok(())
}

/// Parallel version of [`sum_flux_tables`], split over disjoint output slices.
pub fn sum_flux_tables_par(
    current_density: &[f64],
    cell_area: f64,
    tables: &[f64],
    out: &mut [f64],
) -> Result<(), &'static str> {
    let sum = table_chunk_sum(current_density, cell_area, tables, out.len())?;
    let chunk = chunksize(out.len());
    out.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, out)| sum(i * chunk, out));
    Ok(())
}

fn table_chunk_sum(
    density: &[f64],
    cell_area: f64,
    tables: &[f64],
    n: usize,
) -> Result<impl Fn(usize, &mut [f64]), &'static str> {
    if density.len().checked_mul(n) != Some(tables.len()) {
        return Err("Table length must match source and target counts");
    }
    Ok(move |offset: usize, out: &mut [f64]| {
        out.fill(0.0);
        let count = out.len();
        for (source, &j) in density.iter().enumerate() {
            let current = cell_area * j;
            let start = source * n + offset;
            for (value, coefficient) in out.iter_mut().zip(&tables[start..start + count]) {
                *value += current * coefficient;
            }
        }
    })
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
    let [dx, dy] = [grids.0, grids.1].map(|axis| axis[1] - axis[0]);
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
    let (mut edge_flux, mut edge_length) = (0.0, 0.0);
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
    use ndarray::Array;

    #[test]
    fn flux_rhs_and_reusable_lu() {
        let r = Array::linspace(0.5, 1.1, 7);
        let z = Array::linspace(-0.4, 0.4, 9);
        let grids = (r.as_slice().unwrap(), z.as_slice().unwrap());
        let solver = FluxSolver::new(grids).unwrap();
        let mut memory = MemBuffer::new(solver.solve_scratch(2));
        let expected = Array::from_shape_fn((2, r.len(), z.len()), |(col, i, j)| {
            (col + 1) as f64 * (r[i].powi(4) + z[j].powi(3))
        });
        // Delta*(r^4 + z^3) = 8r^2 + 6z. Boundary rows impose the flux itself.
        let forcing = Array::from_shape_fn(expected.raw_dim(), |(col, i, j)| {
            if i == 0 || i == r.len() - 1 || j == 0 || j == z.len() - 1 {
                expected[[col, i, j]]
            } else {
                (col + 1) as f64 * (8.0 * r[i].powi(2) + 6.0 * z[j])
            }
        });
        let mut rhs = forcing.clone();
        // Reuse both output and scratch storage for two RHS columns and both current signs.
        for scale in [1.0, -3.0] {
            rhs.assign(&(&forcing * scale));
            solver
                .solve_in_place(rhs.as_slice_mut().unwrap(), 2, MemStack::new(&mut memory))
                .unwrap();
            let error = &rhs - &expected * scale;
            assert!(error.iter().all(|err| err.abs() < 1e-11));
        }
        let mut empty = MemBuffer::new(StackReq::empty());
        let rhs = rhs.as_slice_mut().unwrap();
        let result = solver.solve_in_place(rhs, 2, MemStack::new(&mut empty));
        assert!(result.is_err());

        // Serial and parallel RHS assembly agree for a signed source and for zero current.
        let mut density = Array::zeros((r.len(), z.len()));
        density[[3, 4]] = -2.0;
        let density = density.as_slice_mut().unwrap();
        let mut sources = [(0.0, 0.0, 0.0); 1];
        let (mut serial, mut parallel) = (vec![0.0; density.len()], vec![0.0; density.len()]);
        assert!(flux_rhs(grids, density, &mut [], &mut serial).is_err());
        flux_rhs(grids, density, &mut sources, &mut serial).unwrap();
        flux_rhs_par(grids, density, &mut sources, &mut parallel).unwrap();
        assert_eq!(serial, parallel);
        assert!((serial[3 * z.len() + 4] - 2.0 * TAU * MU_0 * r[3]).abs() < 1e-20);
        assert!(serial[0] < 0.0);
        density.fill(0.0);
        // Workspace is required only for nonzero sources.
        flux_rhs(grids, density, &mut [], &mut serial).unwrap();
        assert!(serial.iter().all(|x| *x == 0.0));
        density[0] = 1.0;
        assert!(flux_rhs(grids, density, &mut sources, &mut serial).is_err());
    }

    #[test]
    fn fourth_order_derivatives_include_boundary_stencils_and_overwrite_outputs() {
        let r = Array::linspace(0.5_f64, 1.0, 6);
        // A decreasing z axis checks the stencil signs in both grid directions.
        let z = Array::linspace(0.4_f64, -0.3, 8);
        let grids = (r.as_slice().unwrap(), z.as_slice().unwrap());
        let values = Array::from_shape_fn((r.len(), z.len()), |(i, j)| {
            r[i].powi(4) * z[j].powi(3) + r[i] * z[j].powi(2)
        });
        let values = values.as_slice().unwrap();
        let (mut dx, mut dy) = (vec![f64::NAN; values.len()], vec![f64::NAN; values.len()]);
        gradient_order4(values, grids, (&mut dx, &mut dy)).unwrap();
        let (dr, dz) = (dx.clone(), dy.clone());
        // Reuse derivative buffers for Br and Bz from the same analytic flux.
        calc_flux_density_from_flux(values, grids, (&mut dx, &mut dy)).unwrap();
        // Mixed powers check both axes, including their one-sided boundary stencils.
        for k in 0..values.len() {
            let (r, z) = (r[k / z.len()], z[k % z.len()]);
            assert!((dr[k] - (4.0 * r.powi(3) * z.powi(3) + z.powi(2))).abs() < 1e-12);
            assert!((dz[k] - (3.0 * r.powi(4) * z.powi(2) + 2.0 * r * z)).abs() < 1e-12);
            assert!((dx[k] + dz[k] / (TAU * r)).abs() < 1e-12);
            assert!((dy[k] - dr[k] / (TAU * r)).abs() < 1e-12);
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
