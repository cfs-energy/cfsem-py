"""Axisymmetric finite-difference flux solve helpers."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from .cfsem import FluxSolver as _FluxSolver
from .cfsem import calc_flux_density_from_flux as _calc_flux_density_from_flux
from .cfsem import flux_rhs as _flux_rhs
from .cfsem import gradient_order4 as _gradient_order4
from .cfsem import sum_flux_tables as _sum_flux_tables


def _apply_mesh_operator(
    operator: Callable, values: NDArray, xmesh: NDArray, ymesh: NDArray
) -> tuple[NDArray, NDArray]:
    """Normalize mesh storage and preserve complex values through real Rust kernels."""
    if values.ndim != 2 or xmesh.shape != values.shape or ymesh.shape != values.shape:
        raise ValueError("values and coordinate meshes must have the same 2D shape")
    xs = np.ascontiguousarray(xmesh[:, :1], dtype=np.float64).ravel()
    ys = np.ascontiguousarray(ymesh[:1, :], dtype=np.float64).ravel()
    real = operator(np.ascontiguousarray(values.real, dtype=np.float64).ravel(), xs, ys)
    if np.iscomplexobj(values):
        imag = operator(np.ascontiguousarray(values.imag, dtype=np.float64).ravel(), xs, ys)
        real = (real[0] + 1j * imag[0], real[1] + 1j * imag[1])
    return real[0].reshape(values.shape), real[1].reshape(values.shape)


def gradient_order4(z: NDArray, xmesh: NDArray, ymesh: NDArray) -> tuple[NDArray, NDArray]:
    """
    Calculate gradient by 4th-order finite difference.

    `numpy.gradient` exists and is fast and convenient, but only uses a second-order difference,
    which produces unacceptable error in B-fields (well over 1% for typical geometries).

    ## Errors

        * If the input grids are not regular
        * If any input grid dimensions have size less than 6

    ## References

        * [1] “Finite difference coefficient,” Wikipedia. Aug. 22, 2023.
              Accessed: Mar. 29, 2024. [Online].
              Available: https://en.wikipedia.org/w/index.php?title=Finite_difference_coefficient

    Args:
        z: [<xunits>] 2D array of values on which to calculate the gradient
        xmesh: [m] 2D array of coordinates of first dimension
        ymesh: [m] 2D array of coordinates of second dimension

    Returns:
        (dzdx, dzdy) [<xunits>/m] 2D arrays of gradient components
    """
    return _apply_mesh_operator(_gradient_order4, z, xmesh, ymesh)


def calc_flux_density_from_flux(psi: NDArray, rmesh: NDArray, zmesh: NDArray) -> tuple[NDArray, NDArray]:
    """
    Back-calculate B-field from poloidal flux per Wesson eqn 3.2.2 by 4th-order finite difference,
    modified to use total poloidal flux instead of flux per radian.

    This avoids an expensive sum over filamentized contributions at the expense of some numerical error.

    # Errors

        * If the input grids are not regular
        * If any input grid dimensions have size less than 6
        * If `rmesh` contains non-positive radii

    # References

        * [1] J. Wesson, Tokamaks. Oxford, New York: Clarendon Press, 1987.

    Args:
        psi: [Wb] poloidal flux
        rmesh: [m] 2D r-coordinates
        zmesh: [m] 2D z-coordinates

    Returns:
        (br, bz) [T] 2D arrays of poloidal flux density
    """
    assert not np.any(rmesh <= 0.0), "rmesh must be strictly positive"
    return _apply_mesh_operator(_calc_flux_density_from_flux, psi, rmesh, zmesh)


def flux_solver(grids: tuple[NDArray, NDArray], *, par: bool = True) -> Callable[[NDArray], NDArray]:
    """
    Linear solver for extracting a flux field from a toroidal current density distribution
    using a 4th-order finite difference approximation of the Grad-Shafranov PDE.
    For `jtor` toroidal current density shaped like (nr, nz), call like `psi = flux_solver(rhs)`
    to get `psi` in [Wb] or [V-s], where `rhs = -2.0 * np.pi * mu_0 * rmesh * jtor` with the boundary
    values set to the circular-filament solved flux.

    Args:
        grids: [m] regular 1D r,z grids. The fourth-order Grad-Shafranov stencil
            requires strictly increasing grids with positive radius and at least
            7 points on each axis.
        par: Use up to four Rayon workers for numeric LU factorization. Defaults to True.

    Returns:
        solver: Factorized solver, called as `solver(rhs)`. Each solve runs sequentially.
    """
    rgrid, zgrid = grids
    factorization = _FluxSolver(
        np.ascontiguousarray(rgrid, dtype=np.float64), np.ascontiguousarray(zgrid, dtype=np.float64), par=par
    )
    size = rgrid.size * zgrid.size

    def solve(rhs: NDArray) -> NDArray:
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != size:
            raise ValueError("RHS shape must match the flux operator")
        if not np.can_cast(rhs.dtype, np.float64):
            raise TypeError("RHS values must be safely convertible to float64")
        nrhs = rhs.shape[1] if rhs.ndim == 2 else 1
        result = factorization.solve(np.ascontiguousarray(rhs.T, dtype=np.float64).ravel(), nrhs)
        return result.reshape(rhs.T.shape).T

    return solve


def _validate_flux_mesh_inputs(
    grids: tuple[NDArray, NDArray],
    meshes: tuple[NDArray, NDArray],
    current_density: NDArray,
    tol: float = 1e-6,
) -> None:
    """Best-effort validation that the mesh arrays are consistent with the FD grid ordering."""
    rgrid, zgrid = grids
    rmesh, zmesh = meshes
    expected_shape = (rgrid.size, zgrid.size)
    transposed_shape = (zgrid.size, rgrid.size)

    if (
        rmesh.shape != expected_shape
        or zmesh.shape != expected_shape
        or current_density.shape != expected_shape
    ):
        assert not (
            rgrid.size != zgrid.size
            and rmesh.shape == transposed_shape
            and zmesh.shape == transposed_shape
            and current_density.shape == transposed_shape
        ), "meshes and current_density appear transposed; use np.meshgrid(..., indexing='ij')"
        raise AssertionError(f"meshes and current_density must all have shape {expected_shape}")

    r_axis_matches = np.allclose(rmesh[:, 0], rgrid, rtol=tol, atol=tol)
    z_axis_matches = np.allclose(zmesh[0, :], zgrid, rtol=tol, atol=tol)
    assert (
        r_axis_matches and z_axis_matches
    ), "meshes must be consistent with grids and use np.meshgrid(..., indexing='ij')"


def solve_flux_axisymmetric(
    grids: tuple[NDArray, NDArray],
    meshes: tuple[NDArray, NDArray],
    current_density: NDArray,
    solver: Callable[[NDArray], NDArray] | None = None,
    *,
    par: bool = True,
) -> NDArray:
    """
    Calculate the flux field associated with a given toroidal current density distribution,
    by solving the Grad-Shafranov PDE.

    This calculation is most commonly used for the plasma, but is in fact more general,
    and applies to anything with an equivalent toroidal current density and axisymmetry.

    Args:
        grids: [m] 1D r,z regular coordinate grids. The fourth-order solve requires
            strictly increasing grids with positive radius and at least 7 points
            on each axis.
        meshes: [m] 2D meshgrids made from grids like np.meshgrid(*grids, indexing="ij")
        current_density: [A/m^2], shape (nr, nz), toroidal current density on finite-difference mesh
            with zero values on the finite-difference boundary
        solver: Optionally, provide a pre-initialized linear solver. See `cfsem.flux_solver`.
        par: Parallelize factorization when no solver is supplied. Defaults to True.

    Returns:
        poloidal flux field, [Wb] with shape (nr, nz)
    """
    _validate_flux_mesh_inputs(grids, meshes, current_density)
    rhs = _flux_rhs(
        np.ascontiguousarray(grids[0], dtype=np.float64),
        np.ascontiguousarray(grids[1], dtype=np.float64),
        np.ascontiguousarray(current_density, dtype=np.float64).ravel(),
    )
    psi = flux_solver(grids, par=par)(rhs) if solver is None else solver(rhs)
    return psi.reshape(meshes[0].shape)


def sum_flux_tables(current_density: NDArray, cell_area: float, tables: NDArray) -> NDArray:
    """Calculate flux by summing precomputed source-cell responses.

    Args:
        current_density: (A/m²), shape (nr, nz), signed toroidal current density.
        cell_area: (m²), area of each source cell.
        tables: (Wb/A), shape (nr, nz, nr, nz) or (nr*nz, nr, nz), source axes first.

    Returns:
        Poloidal flux (Wb), shape (nr, nz).

    Raises:
        ValueError: If the density or table shapes do not match.
    """
    if current_density.ndim != 2 or tables.shape not in (
        (*current_density.shape, *current_density.shape),
        (current_density.size, *current_density.shape),
    ):
        raise ValueError("tables must have shape (nr, nz, nr, nz) or (nr*nz, nr, nz)")
    return _sum_flux_tables(
        np.ascontiguousarray(current_density, dtype=np.float64).ravel(),
        cell_area,
        np.ascontiguousarray(tables, dtype=np.float64).ravel(),
    ).reshape(current_density.shape)


__all__ = [
    "gradient_order4",
    "calc_flux_density_from_flux",
    "flux_solver",
    "solve_flux_axisymmetric",
    "sum_flux_tables",
]
