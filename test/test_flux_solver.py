from functools import partial

import numpy as np
from numpy.testing import assert_allclose
from pytest import raises

import cfsem
from cfsem.flux_solver import gradient_order4


def test_gradient_order4_convergence():
    # Compare both grids with NumPy and the analytic derivative.
    for n, rtol, atol in ((10, 0.1, 2e-4), (100, 0.01, 2e-8)):
        x, y = np.linspace(-5, 5, n), np.linspace(-7, 7, n)
        xm, ym = np.meshgrid(x, y, indexing="ij")
        values = np.sin(xm / 6) + np.cos(ym / 6)
        grad = gradient_order4(values, xm, ym)
        assert_allclose(np.gradient(values, x, y), grad, rtol=rtol)
        assert_allclose(grad, (np.cos(xm / 6) / 6, -np.sin(ym / 6) / 6), rtol=0, atol=atol)


def test_gradient_order4_minimum_grid_and_integer_inputs():
    x, y = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    z = 2 * x - 3 * y
    # Integer data still give floating-point derivatives on the smallest valid grid.
    dx, dy = gradient_order4(z, x, y)
    assert np.issubdtype(dx.dtype, np.floating) and np.issubdtype(dy.dtype, np.floating)
    assert_allclose(dx, 2.0)
    assert_allclose(dy, -3.0)
    with raises(ValueError, match="at least 6 points"):
        gradient_order4(z[:-1], x[:-1], y[:-1])


def test_calc_flux_density_from_flux_matches_direct_filament_field():
    rgrid = np.linspace(0.5, 1.5, 141)
    zgrid = np.linspace(-0.8, 0.8, 161)
    rmesh, zmesh = np.meshgrid(rgrid, zgrid, indexing="ij")

    ifil = np.array([1.0, -0.7])
    rfil = np.array([0.85, 1.2])
    zfil = np.array([-0.15, 0.25])

    psi = cfsem.flux_circular_filament(ifil, rfil, zfil, rmesh.flatten(), zmesh.flatten(), par=False).reshape(
        rmesh.shape
    )
    br_ref, bz_ref = cfsem.flux_density_circular_filament(
        ifil, rfil, zfil, rmesh.flatten(), zmesh.flatten(), par=False
    )
    br_ref = br_ref.reshape(rmesh.shape)
    bz_ref = bz_ref.reshape(rmesh.shape)

    br_from_psi, bz_from_psi = cfsem.calc_flux_density_from_flux(psi, rmesh, zmesh)

    mask = np.ones_like(rmesh, dtype=bool)
    for rf, zf in zip(rfil, zfil, strict=True):
        mask &= ((rmesh - rf) ** 2 + (zmesh - zf) ** 2) > (0.08**2)

    assert np.allclose(br_from_psi[mask], br_ref[mask], rtol=2e-2, atol=1e-7)
    assert np.allclose(bz_from_psi[mask], bz_ref[mask], rtol=2e-2, atol=1e-7)


def test_calc_flux_density_from_flux_rejects_axis_inclusive_mesh():
    rgrid = np.linspace(0.0, 1.0, 11)
    zgrid = np.linspace(-0.5, 0.5, 13)
    rmesh, zmesh = np.meshgrid(rgrid, zgrid, indexing="ij")
    psi = rmesh**2 + zmesh

    with raises(ValueError, match="strictly positive"):
        cfsem.calc_flux_density_from_flux(psi, rmesh, zmesh)


def test_flux_solver_reuse_and_boundary_condition():
    r, z = np.linspace(0.6, 1.4, 7), np.linspace(-0.4, 0.4, 9)
    rm, zm = np.meshgrid(r, z, indexing="ij")
    edge = np.ones_like(rm, dtype=bool)
    edge[1:-1, 1:-1] = False
    # Delta*(r^4 + z^3) = 8r^2 + 6z. Boundary rows prescribe the flux.
    solver = cfsem.flux_solver((r, z))
    exact = rm**4 + zm**3
    rhs = np.where(edge, exact, 8 * rm**2 + 6 * zm)
    assert_allclose(solver(rhs.ravel()), exact.ravel(), rtol=0, atol=1e-11)

    # Inspect the signed source term before solving, then check all four boundaries.
    density = np.zeros_like(rm)
    density[2:-2, 2:-2] = -2.5e6
    flux = partial(cfsem.solve_flux_axisymmetric, (r, z), (rm, zm), density)
    rhs = flux(solver=lambda b: b)
    assert_allclose(rhs[~edge], -2 * np.pi * cfsem.MU_0 * rm[~edge] * density[~edge], rtol=1e-8)
    psi = flux(solver=solver)
    assert_allclose(psi, flux())
    source = density != 0
    current = density[source] * (r[1] - r[0]) * (z[1] - z[0])
    expected = cfsem.flux_circular_filament(current, rm[source], zm[source], rm[edge], zm[edge])
    assert_allclose(psi[edge], expected)

    density[0, 5] = 2.5e6
    with raises(ValueError, match="finite-difference boundary"):
        flux()


def test_flux_solver_rejects_invalid_grids():
    rgrid = np.linspace(0.6, 1.4, 17)
    zgrid = np.linspace(-0.4, 0.4, 19)
    with raises(ValueError, match="strictly positive"):
        cfsem.flux_solver((np.linspace(0.0, 1.4, 17), zgrid))

    for grids in ((rgrid[:6], zgrid), (rgrid, zgrid[:6])):
        with raises(ValueError, match="at least 7 points"):
            cfsem.flux_solver(grids)
    for grids in ((rgrid[::-1], zgrid), (rgrid, zgrid[::-1])):
        with raises(ValueError, match="strictly increasing"):
            cfsem.flux_solver(grids)

    # The endpoints still increase when an interior step is zero, reversed, or irregular.
    for value in (rgrid[4], rgrid[3], rgrid[5] + 1e-3, np.nan):
        bad_r = rgrid.copy()
        bad_r[5] = value
        with raises(ValueError, match="rgrid must be regular"):
            cfsem.flux_solver((bad_r, zgrid))
    zgrid[7] += 1e-3
    with raises(ValueError, match="zgrid must be regular"):
        cfsem.flux_solver((rgrid, zgrid))


def test_flux_solver_rejects_inconsistent_meshes():
    r, z = np.linspace(0.6, 1.4, 17), np.linspace(-0.4, 0.4, 19)
    # Rectangular grids expose the transpose by shape. Square grids require the axis check.
    for axis, error in ((z, "must all have shape"), (z[: r.size], "consistent with grids")):
        meshes = np.meshgrid(r, axis)
        with raises(ValueError, match=error):
            cfsem.solve_flux_axisymmetric((r, axis), meshes, np.zeros_like(meshes[0]))

    rm, zm = np.meshgrid(r, z, indexing="ij")
    density = np.zeros_like(rm)
    with raises(ValueError, match=r"must all have shape \(17, 19\)"):
        cfsem.solve_flux_axisymmetric((r, z), (rm, zm), density[:-1])
    rm[:, 0] += 0.1
    with raises(ValueError, match="consistent with grids"):
        cfsem.solve_flux_axisymmetric((r, z), (rm, zm), density)


def test_flux_lu_multiple_rhs_and_custom_solver_match_scipy():
    from concurrent.futures import ThreadPoolExecutor

    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import factorized

    rgrid, zgrid = np.linspace(0.6, 1.4, 33), np.linspace(-0.4, 0.4, 41)
    meshes = np.meshgrid(rgrid, zgrid, indexing="ij")
    size = meshes[0].size
    vals, rows, cols = cfsem.gs_operator_order4(rgrid, zgrid)
    reference = factorized(csc_matrix((vals, (rows, cols)), shape=(size, size)))
    solvers = (cfsem.flux_solver((rgrid, zgrid)), cfsem.flux_solver((rgrid, zgrid), par=False))

    # Both factorization modes preserve strided RHS inputs across repeated serial solves.
    rhs = np.sin(np.arange(size * 6).reshape(size, 6))[:, ::2]
    before = rhs.copy()
    for solve in solvers:
        for values in (rhs, rhs[:, 0], -2.0 * rhs):
            assert_allclose(solve(values), reference(values), rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(rhs, before)
    with raises(ValueError, match="RHS shape"):
        solve(rhs[:-1])
    with raises(TypeError):
        solve(rhs.astype(complex))

    # Concurrent calls on the same factors must match serial solves exactly.
    systems = [scale * rhs for scale in range(1, 9)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for values, result in zip(systems, pool.map(solve, systems), strict=True):
            np.testing.assert_array_equal(result, solve(values))

    # SciPy is an independent reference and a callback that accepts no `par` keyword.
    density = -2.5e6 * ((abs(meshes[0] - 1.0) < 0.1) & (abs(meshes[1]) < 0.1))
    flux = partial(cfsem.solve_flux_axisymmetric, (rgrid, zgrid), meshes, density)
    expected = flux(solver=reference)
    assert_allclose(flux(solver=lambda rhs: 2 * reference(rhs)), 2 * expected, rtol=1e-10, atol=1e-11)
    for solver in (*solvers, None):
        for par in (False, True):
            assert_allclose(flux(solver=solver, par=par), expected, rtol=1e-10, atol=1e-11)


def test_strided_gradient_and_flux_recovery():
    r, z = np.linspace(0.5, 1.6, 12), np.linspace(0.4, -0.4, 14)
    rm, zm = np.meshgrid(r, z, indexing="ij")
    psi = (rm**4 * zm**3 + rm * zm**2)[::2, ::2]
    rm, zm = rm[::2, ::2], zm[::2, ::2]
    # Mixed powers check both boundary stencils and the sign on a decreasing z axis.
    dr, dz = cfsem.gradient_order4(z=psi, xmesh=rm, ymesh=zm)
    assert_allclose(dr, 4 * rm**3 * zm**3 + zm**2, rtol=0, atol=1e-12)
    assert_allclose(dz, 3 * rm**4 * zm**2 + 2 * rm * zm, rtol=0, atol=1e-12)
    br, bz = cfsem.calc_flux_density_from_flux(psi=psi, rmesh=rm, zmesh=zm)
    assert_allclose(br, -dz / (2 * np.pi * rm), rtol=0, atol=1e-12)
    assert_allclose(bz, dr / (2 * np.pi * rm), rtol=0, atol=1e-12)
    for operator in (gradient_order4, cfsem.calc_flux_density_from_flux):
        with raises(TypeError):
            operator(psi + 1j, rm, zm)
    with raises(ValueError, match="same 2D shape"):
        cfsem.gradient_order4(psi.ravel(), rm, zm)


def test_distributed_inductance_on_nonuniform_mesh():
    r, z = np.array([0.4, 0.6, 0.9, 1.3, 1.8]), np.array([-1.0, -0.5, -0.1, 0.3, 0.9])
    rm, zm = np.meshgrid(r, z, indexing="ij")
    mask = np.pad(np.full((3, 3), 0.5), 1)
    edge = (np.array([0.3, 1.1, 1.0, 0.3, 0.3]), np.array([-0.3, -0.3, 0.6, 0.6, -0.3]))
    lengths = np.hypot(np.diff(edge[0]), np.diff(edge[1]))
    volume = 2 * np.pi * rm * np.r_[np.diff(r), r[-1] - r[-2]][:, None]
    volume *= np.r_[np.diff(z), z[-1] - z[-2]][None, :]
    internal = np.sum((rm**2 + zm**2) * volume * mask) / cfsem.MU_0
    # Continue the boundary tangent outside the r grid; inside, reproduce the quadratic.
    r_edge = edge[0][:-1]
    r_bound = np.clip(r_edge, r[0], r[-1])
    edge_psi = r_bound**2 + 2 * r_bound * (r_edge - r_bound) + 2 * edge[1][:-1]
    external = np.sum(edge_psi * lengths) / lengths.sum()
    inductance = cfsem.self_inductance_distributed_axisymmetric_conductor
    psi = np.asfortranarray(rm**2 + 2 * zm)
    # Scaling or reversing all current-generated fields preserves inductance.
    for current in (-2.0, 3.0):
        field = current * rm, current * zm
        total, li, le = inductance(current, (r, z), (rm, zm), field, current * psi, mask, edge)
        # Rust and Python permeability constants differ by less than 1 ppb.
        assert_allclose(li, internal, rtol=1e-8)
        assert_allclose(le, external, rtol=1e-14)
        assert total == li + le
    # Reject NumPy complex scalars before a float conversion can discard the imaginary part.
    with raises(TypeError):
        args = (r, z), (rm, zm), (rm, zm), psi, mask, edge
        inductance(np.complex128(1j), *args)  # ty: ignore[invalid-argument-type]
