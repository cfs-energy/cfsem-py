//! NumPy bindings for axisymmetric flux, field recovery, and inductance.

use crate::physics::flux_solver as flux;
use faer::Par;
use faer::dyn_stack::{MemBuffer, MemStack};
use numpy::{
    PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::Borrowed;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Mutex;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFluxSolver>()?;
    m.add_function(wrap_pyfunction!(flux_solver, m)?)?;
    m.add_function(wrap_pyfunction!(solve_flux_axisymmetric, m)?)?;
    m.add_function(wrap_pyfunction!(sum_flux_tables, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_order4, m)?)?;
    m.add_function(wrap_pyfunction!(calc_flux_density_from_flux, m)?)?;
    m.add_function(wrap_pyfunction!(
        self_inductance_distributed_axisymmetric_conductor,
        m
    )?)
}

// Check before conversion: NumPy can cast complex arrays to float and discard the imaginary part.
fn real_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyUntypedArray>> {
    let a = obj.cast_exact::<PyUntypedArray>().cloned().or_else(|_| {
        let a = obj.py().import("numpy")?.call_method1("asarray", (obj,))?;
        a.cast_into().map_err(PyErr::from)
    })?;
    if !matches!(a.dtype().kind(), b'b' | b'i' | b'u' | b'f') {
        return Err(PyTypeError::new_err("Expected real numeric values"));
    }
    Ok(a)
}

fn real_scalar(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if obj.hasattr("dtype")? {
        real_array(obj)?;
    }
    obj.extract()
}

/// Borrow aligned C-order float64 inputs. NumPy converts other real inputs at the binding.
struct Reals<'py>(PyReadonlyArrayDyn<'py, f64>);

impl<'py> FromPyObject<'_, 'py> for Reals<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyArrayDyn<f64>>() {
            Ok(a) if a.is_c_contiguous() && a.is_aligned() => Ok(Self(a.try_readonly()?)),
            _ => {
                let np = obj.py().import("numpy")?;
                let a = np.call_method1("require", (real_array(&obj)?, "float64", "CA"))?;
                Ok(Self(a.extract()?))
            }
        }
    }
}

fn invalid<T>(message: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(message.into()))
}

fn axes<'a>([r, z]: &'a [Reals; 2]) -> PyResult<(&'a [f64], &'a [f64])> {
    let vector = |a: &Reals| matches!(a.0.shape(), [_] | [1, _] | [_, 1]);
    if !vector(r) || !vector(z) {
        return invalid("Expected a coordinate vector");
    }
    Ok((r.0.as_slice()?, z.0.as_slice()?))
}

/// Reusable sparse LU factors for the fourth-order Grad–Shafranov operator.
#[pyclass(name = "FluxSolver", module = "cfsem.cfsem")]
struct PyFluxSolver {
    inner: flux::FluxSolver,
    workspaces: Mutex<Vec<MemBuffer>>,
}

/// Factor the fourth-order Grad–Shafranov operator for repeated solves.
///
/// Args:
///     grids: Regular, increasing (r, z) axes (m), each with at least 7 points and r > 0.
///     par: Use up to four Rayon workers for factorization. Each solve runs sequentially.
///
/// Returns:
///     A callable that solves Delta* psi = rhs for shape (nr*nz,) or (nr*nz, k).
///     Set the interior RHS to -2 pi mu0 r Jtor and the boundary to the prescribed flux.
#[pyfunction(signature = (grids, *, par=true))]
fn flux_solver(py: Python<'_>, grids: [Reals; 2], par: bool) -> PyResult<PyFluxSolver> {
    let grids = axes(&grids)?;
    let par = if par { Par::rayon(0) } else { Par::Seq };
    let inner = py
        .detach(|| flux::FluxSolver::new_with_parallelism(grids, par))
        .map_err(PyValueError::new_err)?;
    let workspaces = Mutex::new(vec![MemBuffer::new(inner.solve_scratch(1))]);
    Ok(PyFluxSolver { inner, workspaces })
}

impl PyFluxSolver {
    fn solve(&self, py: Python<'_>, out: &mut [f64], nrhs: usize) -> PyResult<()> {
        let required = self.inner.solve_scratch(nrhs);
        py.detach(|| {
            // Release the pool lock before solving so concurrent calls can share the factors.
            let lock_error = "Flux solve workspace lock is poisoned";
            let pool = || self.workspaces.lock().map_err(|_| lock_error);
            let cached = pool()?.pop();
            let mut memory = cached.unwrap_or_else(|| MemBuffer::new(required));
            if !MemStack::new(&mut memory).can_hold(required) {
                memory = MemBuffer::new(required);
            }
            let scratch = MemStack::new(&mut memory);
            let result = self.inner.solve_in_place(out, nrhs, scratch);
            pool()?.push(memory);
            result
        })
        .map_err(PyValueError::new_err)
    }
}

#[pymethods]
impl PyFluxSolver {
    /// Solve a real RHS of shape (nr*nz,) or (nr*nz, k). Return flux (Wb) with the same shape.
    fn __call__<'py>(&self, rhs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rhs = real_array(rhs)?;
        let nrhs = match rhs.shape() {
            [n] if *n == self.inner.size() => 1,
            [n, k] if *n == self.inner.size() => *k,
            _ => return invalid("RHS shape must match the flux operator"),
        };
        // Copy once into the result. faer overwrites its column-major input.
        let out = rhs
            .call_method1("astype", ("float64", "F", "safe", false, true))?
            .cast_into::<PyArrayDyn<f64>>()?;
        self.solve(rhs.py(), out.try_readwrite()?.as_slice_mut()?, nrhs)?;
        Ok(out)
    }
}

/// Solve the Grad–Shafranov equation with circular-filament flux on the boundary.
///
/// Args:
///     grids: Regular, increasing (r, z) axes (m), each with at least 7 points and r > 0.
///     meshes: Coordinate meshes (m) from np.meshgrid(*grids, indexing="ij").
///     current_density: Toroidal current density (A/m²), shape (nr, nz), zero on the boundary.
///     solver: Optional callable that receives one flattened RHS and returns the flux.
///     par: Use up to four workers for factorization when no solver is supplied.
///
/// Returns:
///     Total poloidal flux (Wb), shape (nr, nz).
#[pyfunction(signature = (grids, meshes, current_density, solver=None, *, par=true))]
fn solve_flux_axisymmetric<'py>(
    py: Python<'py>,
    grids: [Reals; 2],
    meshes: [Reals; 2],
    current_density: Reals,
    solver: Option<&Bound<'py, PyAny>>,
    par: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (r, z) = axes(&grids)?;
    let (nr, nz) = (r.len(), z.len());
    let [rm, zm] = meshes;
    let shapes = [rm.0.shape(), zm.0.shape(), current_density.0.shape()];
    if shapes != [[nr, nz]; 3] {
        if shapes == [[nz, nr]; 3] {
            return invalid("Meshes appear transposed. Use np.meshgrid(..., indexing='ij')");
        }
        return invalid(format!(
            "Meshes and current_density must all have shape ({nr}, {nz})"
        ));
    }
    let close = |(&a, &b): (&f64, &f64)| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
    if nr == 0
        || nz == 0
        || !rm.0.as_slice()?.iter().step_by(nz).zip(r).all(close)
        || !zm.0.as_slice()?.iter().zip(z).all(close)
    {
        return invalid("Meshes must be consistent with grids and use indexing='ij'");
    }
    let density = current_density.0.as_slice()?;
    let mut rhs = vec![0.0; density.len()];
    py.detach(|| {
        let count = density.iter().filter(|&&j| j != 0.0).count();
        let mut sources = vec![(0.0, 0.0, 0.0); count];
        flux::flux_rhs_par((r, z), density, &mut sources, &mut rhs)
    })
    .map_err(PyValueError::new_err)?;

    match solver {
        None => flux_solver(py, grids, par)?.solve(py, &mut rhs, 1)?,
        Some(f) => match f.cast::<PyFluxSolver>() {
            Ok(lu) => lu.borrow().solve(py, &mut rhs, 1)?,
            Err(_) => {
                let result = f.call1((PyArray1::from_vec(py, rhs),))?;
                return result.extract::<Reals>()?.0.reshape([nr, nz]);
            }
        },
    }
    PyArray1::from_vec(py, rhs).reshape([nr, nz])
}

/// Sum source-cell flux responses weighted by current density and cell area.
///
/// Args:
///     current_density: Signed toroidal current density (A/m²), shape (nr, nz).
///     cell_area: Source cell area (m²).
///     tables: Flux per unit current (Wb/A), shape (nr, nz, nr, nz) or (nr*nz, nr, nz).
///
/// Returns:
///     Total poloidal flux (Wb), shape (nr, nz).
#[pyfunction]
fn sum_flux_tables<'py>(
    py: Python<'py>,
    current_density: Reals,
    #[pyo3(from_py_with = real_scalar)] cell_area: f64,
    tables: Reals,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let density = current_density.0.as_slice()?;
    let &[nr, nz] = current_density.0.shape() else {
        return invalid("current_density must be two-dimensional");
    };
    if tables.0.shape() != [nr, nz, nr, nz] && tables.0.shape() != [density.len(), nr, nz] {
        return invalid("tables must have shape (nr, nz, nr, nz) or (nr*nz, nr, nz)");
    }
    let tables = tables.0.as_slice()?;
    let mut out = vec![0.0; density.len()];
    py.detach(|| flux::sum_flux_tables_par(density, cell_area, tables, &mut out))
        .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out).reshape([nr, nz])
}

type MatrixPair = (Py<PyArray2<f64>>, Py<PyArray2<f64>>);

fn mesh_derivatives(values: Reals, meshes: [Reals; 2], field: bool) -> PyResult<MatrixPair> {
    let [xmesh, ymesh] = meshes;
    let py = values.0.py();
    let shape = values.0.shape();
    if shape.len() != 2 || xmesh.0.shape() != shape || ymesh.0.shape() != shape {
        return invalid("values and coordinate meshes must have the same 2D shape");
    }
    let (nx, ny) = (shape[0], shape[1]);
    if nx == 0 || ny == 0 {
        return invalid("Each grid dimension must have at least 6 points");
    }
    let values = values.0.as_slice()?;
    let xmesh = xmesh.0.as_slice()?;
    let ys = &ymesh.0.as_slice()?[..ny];
    let (mut dx, mut dy) = (vec![0.0; values.len()], vec![0.0; values.len()]);
    py.detach(|| {
        let xs: Vec<_> = xmesh.iter().step_by(ny).copied().collect();
        let kernel = if field {
            if xmesh.iter().any(|&r| r <= 0.0) {
                return Err("rmesh must be strictly positive");
            }
            flux::calc_flux_density_from_flux
        } else {
            flux::gradient_order4
        };
        kernel(values, (&xs, ys), (&mut dx, &mut dy))
    })
    .map_err(PyValueError::new_err)?;
    let matrix = |v| PyArray1::from_vec(py, v).reshape([nx, ny]);
    Ok((matrix(dx)?.unbind(), matrix(dy)?.unbind()))
}

/// Differentiate a real 2D field with fourth-order finite differences.
///
/// Args:
///     z: Field values, shape (nx, ny).
///     xmesh: Regular x coordinates (m), shape (nx, ny).
///     ymesh: Regular y coordinates (m), shape (nx, ny).
///
/// Returns:
///     (dz/dx, dz/dy) in field units per meter. Each axis requires at least 6 points.
#[pyfunction]
fn gradient_order4(z: Reals, xmesh: Reals, ymesh: Reals) -> PyResult<MatrixPair> {
    mesh_derivatives(z, [xmesh, ymesh], false)
}

/// Recover Br = -dpsi/dz / (2 pi r) and Bz = dpsi/dr / (2 pi r) to fourth order.
///
/// This form of Wesson's Eq. 3.2.2 in *Tokamaks* uses total poloidal flux.
///
/// Args:
///     psi: Real total poloidal flux (Wb), shape (nr, nz).
///     rmesh: Regular positive radii (m), shape (nr, nz).
///     zmesh: Regular vertical coordinates (m), shape (nr, nz).
///
/// Returns:
///     (Br, Bz) in T. Each axis requires at least 6 points.
#[pyfunction]
fn calc_flux_density_from_flux(psi: Reals, rmesh: Reals, zmesh: Reals) -> PyResult<MatrixPair> {
    mesh_derivatives(psi, [rmesh, zmesh], true)
}

/// Compute Li = integral(Bp² dV) / (mu0 I²) and Le = mean_edge(psi) / I.
///
/// Use only the field and flux from this contiguous, single-turn axisymmetric conductor.
/// The edge mean weights the flux at the start of each segment by the segment length.
/// The model assumes an equipotential edge, no nearby high-permeability material, and at
/// least one grid cell of padding around the conductor.
///
/// See [Ejima et al.](https://doi.org/10.1088/0029-5515/22/10/006),
/// [Romero](https://doi.org/10.1088/0029-5515/50/11/115002), and
/// [Wai and Kolemen](https://doi.org/10.48550/arXiv.2306.13163).
///
/// Args:
///     current: Total signed toroidal current (A).
///     grid: Increasing (r, z) axes (m), each with at least 4 points.
///     mesh: Coordinate meshes (m), each of shape (nr, nz).
///     b_part: (Br, Bz) fields (T), each of shape (nr, nz).
///     psi_part: Total poloidal flux (Wb), shape (nr, nz).
///     mask: Fraction of each cell inside the conductor, shape (nr, nz).
///     edge_path: Closed (r, z) path (m) with the endpoint repeated.
///
/// Returns:
///     (total, internal, external) self-inductance in H.
#[pyfunction]
fn self_inductance_distributed_axisymmetric_conductor(
    #[pyo3(from_py_with = real_scalar)] current: f64,
    grid: [Reals; 2],
    mesh: [Reals; 2],
    b_part: [Reals; 2],
    psi_part: Reals,
    mask: Reals,
    edge_path: [Reals; 2],
) -> PyResult<(f64, f64, f64)> {
    let py = psi_part.0.py();
    let grid = axes(&grid)?;
    let shape = [grid.0.len(), grid.1.len()];
    let mut inputs = mesh.iter().chain(&b_part).chain([&psi_part, &mask]);
    if inputs.any(|a| a.0.shape() != shape) {
        return invalid("Mesh, fields, flux, and mask must have shape (nr, nz)");
    }
    let mesh = (mesh[0].0.as_slice()?, mesh[1].0.as_slice()?);
    let b_part = (b_part[0].0.as_slice()?, b_part[1].0.as_slice()?);
    let psi_part = psi_part.0.as_slice()?;
    let mask = mask.0.as_slice()?;
    let edge_path = axes(&edge_path)?;
    py.detach(|| {
        flux::self_inductance_distributed_axisymmetric_conductor(
            current, grid, mesh, b_part, psi_part, mask, edge_path,
        )
    })
    .map_err(PyValueError::new_err)
}
