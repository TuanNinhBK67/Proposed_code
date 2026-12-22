import numpy as np
import numbers
from scipy.optimize import linprog

def spherical_j0(x):
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("spherical_j0 expects real input, got a complex value")
    if not (np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.floating)):
        raise ValueError(f"spherical_j0 expects real numbers, got dtype {x.dtype}")
    x = x.astype(np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("spherical_j0 input contains NaN or inf")
    # np.sinc(t) = sin(pi t) / (pi t) and np.sinc(0) = 1, so j0(x) = np.sinc(x / pi).
    return np.sinc(x / np.pi) # In numpy: np.sinc(t) = sin(pi.t) / pi.t

def generate_fas_grid(Nx, Ny, Wx, Wy, wavelength):
    for name, value in (("Nx", Nx), ("Ny", Ny)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    for name, value in (("Wx", Wx), ("Wy", Wy), ("wavelength", wavelength)):
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    # Eq. (1)
    if Nx == 1:
        xs = np.array([Wx * wavelength / 2.0])
    else:
        xs = np.arange(Nx) / (Nx - 1) * (Wx * wavelength)
    if Ny == 1:
        ys = np.array([Wy * wavelength / 2.0])
    else:
        ys = np.arange(Ny) / (Ny - 1) * (Wy * wavelength)

    # Row-major flattening (p = n_y * Nx + n_x): x cycles inside each row,
    # y is constant within a row.
    x = np.tile(xs, Ny)     # [x0, x1, ..., x_{Nx-1}, x0, x1, ...]
    y = np.repeat(ys, Nx)   # [y0, y0, ..., y0, y1, y1, ...]
    return np.stack([x, y], axis=1) # ghép lại: ny * Nx + nx là port (nx, ny)

def generate_sim_grid(n_sx, n_sy, d_a):
    for name, value in (("n_sx", n_sx), ("n_sy", n_sy)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if (isinstance(d_a, bool) or not isinstance(d_a, numbers.Real)
            or not np.isfinite(d_a) or d_a <= 0):
        raise ValueError(f"d_a must be a positive finite number, got {d_a!r}")

    # Eq. (5) with zero-based indices: offset from the layer centre.
    xs = (np.arange(n_sx) - (n_sx - 1) / 2.0) * d_a
    ys = (np.arange(n_sy) - (n_sy - 1) / 2.0) * d_a

    # Row-major flattening, same convention as generate_fas_grid.
    x = np.tile(xs, n_sy)
    y = np.repeat(ys, n_sx)
    return np.stack([x, y], axis=1)

def generate_feed_positions(U, wavelength):
    if isinstance(U, bool) or not isinstance(U, numbers.Integral) or U < 1:
        raise ValueError(f"U must be a positive integer, got {U!r}")
    if (isinstance(wavelength, bool) or not isinstance(wavelength, numbers.Real)
            or not np.isfinite(wavelength) or wavelength <= 0):
        raise ValueError(f"wavelength must be a positive finite number, got {wavelength!r}")

    # Eq. (5) with a zero-based u: offset from the array centre, spacing lambda / 2.
    x = (np.arange(U) - (U - 1) / 2.0) * (wavelength / 2.0)
    y = np.zeros(U)
    return np.stack([x, y], axis=1)

def sample_positions(rng, n, area, margin, avoid = None, min_dist = None, max_tries = 100):
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    for name, value in (("n", n), ("max_tries", max_tries)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    area = np.asarray(area, dtype=np.float64)
    if area.shape != (2,) or not np.all(np.isfinite(area)) or np.any(area <= 0):
        raise ValueError(f"area must be two positive finite side lengths, got {area!r}")
    if (isinstance(margin, bool) or not isinstance(margin, numbers.Real)
            or not np.isfinite(margin) or margin < 0 or np.any(2 * margin >= area)):
        raise ValueError(f"margin must be >= 0 and smaller than half of each side, got {margin!r}")
    if (avoid is None) != (min_dist is None):
        raise ValueError("avoid and min_dist must be given together")

    low = np.array([margin, margin])
    high = area - margin

    if avoid is not None:
        avoid = np.asarray(avoid, dtype=np.float64)
        if avoid.ndim != 2 or avoid.shape[1] != 2 or not np.all(np.isfinite(avoid)):
            raise ValueError(f"avoid must be a finite array of shape (L, 2), got shape {avoid.shape}")
        if (isinstance(min_dist, bool) or not isinstance(min_dist, numbers.Real)
                or not np.isfinite(min_dist) or min_dist <= 0):
            raise ValueError(f"min_dist must be a positive finite number, got {min_dist!r}")
        usable_area = float(np.prod(high - low))
        excluded_bound = len(avoid) * np.pi * min_dist ** 2
        if excluded_bound >= usable_area:
            raise ValueError(
                f"L*pi*min_dist^2 = {excluded_bound:.1f} m^2 >= usable area {usable_area:.1f} m^2; "
                "an allowed position is not guaranteed")

    pos = rng.uniform(low, high, size=(n, 2))
    if avoid is None:
        return pos

    for _ in range(max_tries - 1):
        # 2D distance from every point to every avoided point, shape (n, L).
        dist = np.linalg.norm(pos[:, None, :] - avoid[None, :, :], axis=-1)
        bad = np.any(dist <= min_dist, axis=1)
        if not bad.any():
            return pos
        pos[bad] = rng.uniform(low, high, size=(int(bad.sum()), 2))   # redraw only invalid points

    dist = np.linalg.norm(pos[:, None, :] - avoid[None, :, :], axis=-1)
    bad = np.any(dist <= min_dist, axis=1)
    if bad.any():
        raise RuntimeError(
            f"{int(bad.sum())} point(s) still within {min_dist} m of an avoided point "
            f"after {max_tries} draws")
    return pos

def pairwise_distances(A, B):
    arrays = []
    for name, value in (("A", A), ("B", B)):
        arr = np.asarray(value)
        if np.iscomplexobj(arr) or not (np.issubdtype(arr.dtype, np.integer)
                                        or np.issubdtype(arr.dtype, np.floating)):
            raise ValueError(f"{name} must contain real numbers, got dtype {arr.dtype}")
        if arr.ndim != 2 or arr.shape[1] < 1:
            raise ValueError(f"{name} must have shape (num_points, d), got {arr.shape}")
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or inf")
        arrays.append(arr)
    A, B = arrays
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"A and B must have the same dimension, got {A.shape[1]} and {B.shape[1]}")

    diff = A[:, None, :] - B[None, :, :]          # (n, m, d)
    return np.sqrt((diff ** 2).sum(axis=-1))      # (n, m)

def deployment_distances(ap_xy, ue_xy, h_ap, h_ue, min_d2d=None):
    for name, value in (("ap_xy", ap_xy), ("ue_xy", ue_xy)):
        if np.ndim(value) != 2 or np.shape(value)[1] != 2:
            raise ValueError(f"{name} must have shape (num_points, 2), got {np.shape(value)}")
    for name, value in (("h_ap", h_ap), ("h_ue", h_ue)):
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    if min_d2d is not None and (isinstance(min_d2d, bool) or not isinstance(min_d2d, numbers.Real)
                                or not np.isfinite(min_d2d) or min_d2d < 0):
        raise ValueError(f"min_d2d must be a finite number >= 0, got {min_d2d!r}")

    d2d = pairwise_distances(ap_xy, ue_xy)                 # (L, K), also validates the values
    if min_d2d is not None and np.any(d2d <= min_d2d):
        l, k = np.unravel_index(np.argmin(d2d), d2d.shape)
        raise ValueError(f"AP {l} and UE {k} are {d2d[l, k]:.3f} m apart in 2D, "
                         f"not more than min_d2d = {min_d2d} m")
    d3d = np.sqrt(d2d ** 2 + (h_ap - h_ue) ** 2)
    return d2d, d3d

def path_loss_umi_nlos(d3d, fc_ghz):
    if (isinstance(fc_ghz, bool) or not isinstance(fc_ghz, numbers.Real)
            or not np.isfinite(fc_ghz) or fc_ghz <= 0):
        raise ValueError(f"fc_ghz must be a positive finite number, got {fc_ghz!r}")
    d3d = np.asarray(d3d)
    if np.iscomplexobj(d3d) or not (np.issubdtype(d3d.dtype, np.integer)
                                    or np.issubdtype(d3d.dtype, np.floating)):
        raise ValueError(f"d3d must contain real numbers, got dtype {d3d.dtype}")
    d3d = d3d.astype(np.float64)
    if not np.all(np.isfinite(d3d)) or np.any(d3d <= 0):
        raise ValueError("d3d must contain positive finite distances")

    return 32.4 + 20.0 * np.log10(fc_ghz) + 31.9 * np.log10(d3d)

def sample_shadowing(rng, shape, sigma_db):
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    dims = (shape,) if isinstance(shape, numbers.Integral) and not isinstance(shape, bool) else shape
    if (not isinstance(dims, tuple) or len(dims) == 0
            or any(isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1 for n in dims)):
        raise ValueError(f"shape must be a positive int or a tuple of positive ints, got {shape!r}")
    if (isinstance(sigma_db, bool) or not isinstance(sigma_db, numbers.Real)
            or not np.isfinite(sigma_db) or sigma_db < 0):
        raise ValueError(f"sigma_db must be a finite number >= 0, got {sigma_db!r}")

    return rng.normal(loc=0.0, scale=sigma_db, size=dims)

def large_scale_gain(pl_db, x_db):
    arrays = []
    for name, a in (("pl_db", pl_db), ("x_db", x_db)):
        a = np.asarray(a)
        if np.iscomplexobj(a) or not (np.issubdtype(a.dtype, np.integer)
                                      or np.issubdtype(a.dtype, np.floating)):
            raise ValueError(f"{name} must contain real numbers, got dtype {a.dtype}")
        a = a.astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must contain finite values")
        arrays.append(a)
    pl, x = arrays
    try:
        total_db = pl + x
    except ValueError:
        raise ValueError(f"pl_db shape {pl.shape} and x_db shape {x.shape} "
                         "cannot be broadcast together") from None

    return 10.0 ** (-total_db / 10.0)

def spatial_correlation(pos, wavelength):
    if (isinstance(wavelength, bool) or not isinstance(wavelength, numbers.Real)
            or not np.isfinite(wavelength) or wavelength <= 0):
        raise ValueError(f"wavelength must be a positive finite number, got {wavelength!r}")
    d = pairwise_distances(pos, pos)

    return spherical_j0(2.0 * np.pi * d / wavelength)

#Eq.(7)
def psd_matrix_sqrt(A, rtol = 1e-10):
    if (isinstance(rtol, bool) or not isinstance(rtol, numbers.Real)
            or not np.isfinite(rtol) or not 0 < rtol < 1):
        raise ValueError(f"rtol must be a number in (0, 1), got {rtol!r}")
    A = np.asarray(A)
    if not (np.issubdtype(A.dtype, np.integer) or np.issubdtype(A.dtype, np.floating)
            or np.iscomplexobj(A)):
        raise ValueError(f"A must contain real or complex numbers, got dtype {A.dtype}")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"A must be a non-empty square matrix, got shape {A.shape}")
    A = A.astype(np.complex128 if np.iscomplexobj(A) else np.float64)
    if not np.all(np.isfinite(A)):
        raise ValueError("A must contain finite values")
    scale = np.max(np.abs(A))
    asym = np.max(np.abs(A - A.conj().T))
    if asym > rtol * scale:
        raise ValueError(f"A is not Hermitian: max|A - A^H| = {asym:.3e} > {rtol:g} * max|A|")

    lam, U = np.linalg.eigh(A)
    if lam[0] < -rtol * max(lam[-1], 0.0):
        raise ValueError(f"A is not positive semidefinite: lam_min = {lam[0]:.3e}, "
                         f"lam_max = {lam[-1]:.3e}")
    s = np.sqrt(np.clip(lam, 0.0, None))
    S = (U * s) @ U.conj().T

    return (S + S.conj().T) / 2.0

def sample_complex_gaussian(rng, shape):
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    dims = (shape,) if isinstance(shape, numbers.Integral) and not isinstance(shape, bool) else shape
    if (not isinstance(dims, tuple) or len(dims) == 0
            or any(isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1 for n in dims)):
        raise ValueError(f"shape must be a positive int or a tuple of positive ints, got {shape!r}")

    real = rng.standard_normal(dims)
    imag = rng.standard_normal(dims)
    return (real + 1j * imag) / np.sqrt(2.0)

def correlated_channel(beta, J_half, G, R_half):
    if (isinstance(beta, bool) or not isinstance(beta, numbers.Real)
            or not np.isfinite(beta) or beta < 0):
        raise ValueError(f"beta must be a finite number >= 0, got {beta!r}")
    mats = []
    for name, M in (("J_half", J_half), ("G", G), ("R_half", R_half)):
        M = np.asarray(M)
        if not (np.issubdtype(M.dtype, np.integer) or np.issubdtype(M.dtype, np.floating)
                or np.iscomplexobj(M)):
            raise ValueError(f"{name} must contain real or complex numbers, got dtype {M.dtype}")
        if M.ndim != 2 or 0 in M.shape:
            raise ValueError(f"{name} must be a non-empty 2D array, got shape {M.shape}")
        if not np.all(np.isfinite(M)):
            raise ValueError(f"{name} must contain finite values")
        mats.append(M)
    J_half, G, R_half = mats
    Np, N = G.shape
    if J_half.shape != (Np, Np):
        raise ValueError(f"J_half must have shape ({Np}, {Np}) to match G {G.shape}, got {J_half.shape}")
    if R_half.shape != (N, N):
        raise ValueError(f"R_half must have shape ({N}, {N}) to match G {G.shape}, got {R_half.shape}")
    return (np.sqrt(beta) * (J_half @ G @ R_half)).astype(np.complex128)

#Eq.(4), Eq.(5)
def rayleigh_sommerfeld_coupling(src_xy, dst_xy, d, area, wavelength):
    for name, v in (("d", d), ("area", area), ("wavelength", wavelength)):
        if (isinstance(v, bool) or not isinstance(v, numbers.Real)
                or not np.isfinite(v) or v <= 0):
            raise ValueError(f"{name} must be a positive finite number, got {v!r}")
    rho = pairwise_distances(dst_xy, src_xy)
    if np.shape(src_xy)[1] != 2:
        raise ValueError(f"positions must have 2 columns (x, y), got {np.shape(src_xy)[1]}")
    r = np.sqrt(rho ** 2 + d ** 2)
    return (area * d / r ** 2) * (1.0 / (2.0 * np.pi * r) - 1j / wavelength) \
        * np.exp(1j * 2.0 * np.pi * r / wavelength)

def build_coupling_matrices(n_s, U, wavelength, d_a, d_feed, d_layer):
    sim_xy = generate_sim_grid(n_s, n_s, d_a)
    feed_xy = generate_feed_positions(U, wavelength)
    area = d_a ** 2
    Q1 = rayleigh_sommerfeld_coupling(feed_xy, sim_xy, d_feed, area, wavelength)
    Q_inter = rayleigh_sommerfeld_coupling(sim_xy, sim_xy, d_layer, area, wavelength)
    return Q1, Q_inter

def phase_matrix(phi):
    phi = np.asarray(phi)
    if np.iscomplexobj(phi) or not (np.issubdtype(phi.dtype, np.integer)
                                    or np.issubdtype(phi.dtype, np.floating)):
        raise ValueError(f"phi must contain real numbers, got dtype {phi.dtype}")
    if phi.ndim != 1 or phi.size == 0:
        raise ValueError(f"phi must be a non-empty 1D array, got shape {phi.shape}")
    phi = phi.astype(np.float64)
    if not np.all(np.isfinite(phi)):
        raise ValueError("phi must contain finite values")
    return np.diag(np.exp(1j * phi))

def cascade_sim(phases, Q_inter):
    phases = np.asarray(phases)
    if phases.ndim != 2 or 0 in phases.shape:
        raise ValueError(f"phases must be a non-empty 2D array (M, N), got shape {phases.shape}")
    Q_inter = np.asarray(Q_inter)
    if not (np.issubdtype(Q_inter.dtype, np.integer) or np.issubdtype(Q_inter.dtype, np.floating)
            or np.iscomplexobj(Q_inter)):
        raise ValueError(f"Q_inter must contain real or complex numbers, got dtype {Q_inter.dtype}")
    M, N = phases.shape
    if Q_inter.shape != (N, N):
        raise ValueError(f"Q_inter must have shape ({N}, {N}) to match phases {phases.shape}, "
                         f"got {Q_inter.shape}")
    if not np.all(np.isfinite(Q_inter)):
        raise ValueError("Q_inter must contain finite values")

    B = phase_matrix(phases[0])
    for m in range(1, M):
        B = phase_matrix(phases[m]) @ Q_inter @ B
    return B

def sim_transfer(phases, Q1, Q_inter):
    Q1 = np.asarray(Q1)
    if not (np.issubdtype(Q1.dtype, np.integer) or np.issubdtype(Q1.dtype, np.floating)
            or np.iscomplexobj(Q1)):
        raise ValueError(f"Q1 must contain real or complex numbers, got dtype {Q1.dtype}")
    if Q1.ndim != 2 or 0 in Q1.shape:
        raise ValueError(f"Q1 must be a non-empty 2D array (N, U), got shape {Q1.shape}")
    if not np.all(np.isfinite(Q1)):
        raise ValueError("Q1 must contain finite values")
    B = cascade_sim(phases, Q_inter)
    if Q1.shape[0] != B.shape[1]:
        raise ValueError(f"Q1 must have {B.shape[1]} rows to match phases, got shape {Q1.shape}")
    return B @ Q1

def solve_antenna_ue_lp(beta, U):
    if isinstance(U, bool) or not isinstance(U, numbers.Integral) or U < 1:
        raise ValueError(f"U must be a positive integer, got {U!r}")
    beta = np.asarray(beta)
    if np.iscomplexobj(beta) or not (np.issubdtype(beta.dtype, np.integer)
                                     or np.issubdtype(beta.dtype, np.floating)):
        raise ValueError(f"beta must contain real numbers, got dtype {beta.dtype}")
    if beta.ndim != 2 or 0 in beta.shape:
        raise ValueError(f"beta must be a non-empty 2D array (L, K), got shape {beta.shape}")
    beta = beta.astype(np.float64)
    if not np.all(np.isfinite(beta)) or np.any(beta < 0) or not np.any(beta > 0):
        raise ValueError("beta must be finite, >= 0 and not all zero")
    L, K = beta.shape
    if L * U < K:
        raise ValueError(f"infeasible association: L*U = {L * U} < K = {K}")

    # variable index (l, u, k) -> (l*U + u)*K + k
    c = -np.repeat(beta / beta.max(), U, axis=0).ravel()
    A_eq = np.kron(np.eye(L * U), np.ones((1, K)))          # (LU, LUK): one UE per antenna
    b_eq = np.ones(L * U)
    A_ub = -np.kron(np.ones((1, L * U)), np.eye(K))         # (K, LUK): at least one antenna per UE
    b_ub = -np.ones(K)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0),
                  method="highs-ds",
                  options={"primal_feasibility_tolerance": 1e-10,
                           "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(f"association LP failed: {res.message}")
    x = res.x
    if np.max(np.minimum(np.abs(x), np.abs(x - 1.0))) > 1e-9:
        raise RuntimeError("association LP returned a non-binary solution")
    F = np.rint(x).astype(np.int64).reshape(L, U, K)
    if not (np.all(F.sum(axis=2) == 1) and np.all(F.sum(axis=(0, 1)) >= 1)):
        raise RuntimeError("rounded association violates the constraints")

    return F

def assign_fas_controllers(d2d):
    d2d = np.asarray(d2d)
    if np.iscomplexobj(d2d) or not (np.issubdtype(d2d.dtype, np.integer)
                                    or np.issubdtype(d2d.dtype, np.floating)):
        raise ValueError(f"d2d must contain real numbers, got dtype {d2d.dtype}")
    if d2d.ndim != 2 or 0 in d2d.shape:
        raise ValueError(f"d2d must be a non-empty 2D array (L, K), got shape {d2d.shape}")
    if not np.all(np.isfinite(d2d)) or np.any(d2d < 0):
        raise ValueError("d2d must contain finite distances >= 0")

    return np.argmin(d2d, axis=0).astype(np.int64)

def validate_activation_mask(mask, Np):
    if isinstance(Np, bool) or not isinstance(Np, numbers.Integral) or Np < 1:
        raise ValueError(f"Np must be a positive integer, got {Np!r}")
    mask = np.asarray(mask)
    if not (mask.dtype == bool or np.issubdtype(mask.dtype, np.integer)
            or np.issubdtype(mask.dtype, np.floating)):
        raise ValueError(f"mask must be bool, integer or float, got dtype {mask.dtype}")
    if mask.shape != (Np,):
        raise ValueError(f"mask must have shape ({Np},), got {mask.shape}")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("mask entries must be exactly 0 or 1")
    b = mask.astype(np.int64)
    if b.sum() < 1:
        raise ValueError("mask must activate at least one port")

    return b

def active_port_indices(mask, Np):
    b = validate_activation_mask(mask, Np)
    return np.flatnonzero(b).astype(np.int64)

def activation_matrix(mask, Np):
    idx = active_port_indices(mask, Np)
    return np.eye(Np)[:, idx]

def switching_count(mask_now, mask_prev, Np):
    b_now = validate_activation_mask(mask_now, Np)
    b_prev = validate_activation_mask(mask_prev, Np)
    return int(np.sum(np.abs(b_now - b_prev)))

def effective_channel(Hbar, T, mask):
    mats = []
    for name, M in (("Hbar", Hbar), ("T", T)):
        M = np.asarray(M)
        if not (np.issubdtype(M.dtype, np.integer) or np.issubdtype(M.dtype, np.floating)
                or np.iscomplexobj(M)):
            raise ValueError(f"{name} must contain real or complex numbers, got dtype {M.dtype}")
        if M.ndim != 2 or 0 in M.shape:
            raise ValueError(f"{name} must be a non-empty 2D array, got shape {M.shape}")
        if not np.all(np.isfinite(M)):
            raise ValueError(f"{name} must contain finite values")
        mats.append(M)
    Hbar, T = mats
    if Hbar.shape[1] != T.shape[0]:
        raise ValueError(f"Hbar {Hbar.shape} and T {T.shape} have different inner sizes")
    idx = active_port_indices(mask, Hbar.shape[0])
    return (Hbar[idx, :] @ T).astype(np.complex128)

def power_amplitude_matrix(p, P_max):
    if (isinstance(P_max, bool) or not isinstance(P_max, numbers.Real)
            or not np.isfinite(P_max) or P_max <= 0):
        raise ValueError(f"P_max must be a positive finite number, got {P_max!r}")
    p = np.asarray(p)
    if np.iscomplexobj(p) or not (np.issubdtype(p.dtype, np.integer)
                                  or np.issubdtype(p.dtype, np.floating)):
        raise ValueError(f"p must contain real numbers, got dtype {p.dtype}")
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"p must be a non-empty 1D array (U,), got shape {p.shape}")
    p = p.astype(np.float64)
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("p must contain finite powers >= 0")
    if p.sum() > P_max * (1.0 + 1e-12):
        raise ValueError(f"power budget exceeded: sum(p) = {p.sum():.6g} W > P_max = {P_max:.6g} W")

    return np.diag(np.sqrt(p))

def aggregate_stream_channels(H_eff_list, P_list, F):
    F = np.asarray(F)
    if not (F.dtype == bool or np.issubdtype(F.dtype, np.integer) or np.issubdtype(F.dtype, np.floating)):
        raise ValueError(f"F must be bool, integer or float 0/1, got dtype {F.dtype}")
    if F.ndim != 3 or 0 in F.shape:
        raise ValueError(f"F must be a non-empty 3D array (L, U, K), got shape {F.shape}")
    if not np.all((F == 0) | (F == 1)):
        raise ValueError("F entries must be exactly 0 or 1")
    F = F.astype(np.int64)
    L, U, K = F.shape
    if len(H_eff_list) != L or len(P_list) != L:
        raise ValueError(f"H_eff_list and P_list must have L = {L} entries, "
                         f"got {len(H_eff_list)} and {len(P_list)}")
    D = None
    for l in range(L):
        H = np.asarray(H_eff_list[l])
        P = np.asarray(P_list[l])
        for name, M in (("H_eff_list", H), ("P_list", P)):
            if not (np.issubdtype(M.dtype, np.integer) or np.issubdtype(M.dtype, np.floating)
                    or np.iscomplexobj(M)) or M.ndim != 2 or not np.all(np.isfinite(M)):
                raise ValueError(f"{name}[{l}] must be a finite 2D real/complex array")
        if H.shape[1] != U or H.shape[0] == 0:
            raise ValueError(f"H_eff_list[{l}] must have shape (n_k, {U}), got {H.shape}")
        if P.shape != (U, U):
            raise ValueError(f"P_list[{l}] must have shape ({U}, {U}), got {P.shape}")
        if D is not None and H.shape[0] != D.shape[0]:
            raise ValueError(f"H_eff_list[{l}] has {H.shape[0]} rows, expected {D.shape[0]} (same mask)")
        term = H @ P @ F[l]
        D = term.astype(np.complex128) if D is None else D + term
    return D

def mmse_combiner(D, k, sigma2):
    if (isinstance(sigma2, bool) or not isinstance(sigma2, numbers.Real)
            or not np.isfinite(sigma2) or sigma2 <= 0):
        raise ValueError(f"sigma2 must be a positive finite number, got {sigma2!r}")
    D = np.asarray(D)
    if not (np.issubdtype(D.dtype, np.integer) or np.issubdtype(D.dtype, np.floating)
            or np.iscomplexobj(D)):
        raise ValueError(f"D must contain real or complex numbers, got dtype {D.dtype}")
    if D.ndim != 2 or 0 in D.shape:
        raise ValueError(f"D must be a non-empty 2D array (n_k, K), got shape {D.shape}")
    if not np.all(np.isfinite(D)):
        raise ValueError("D must contain finite values")
    n_k, K = D.shape
    if isinstance(k, bool) or not isinstance(k, numbers.Integral) or not 0 <= k < K:
        raise ValueError(f"k must be an integer in [0, {K}), got {k!r}")
    D = D.astype(np.complex128)

    A = D @ D.conj().T + sigma2 * np.eye(n_k)
    return np.linalg.solve(A, D[:, k])

def compute_sinr(w, D, k, sigma2):
    if (isinstance(sigma2, bool) or not isinstance(sigma2, numbers.Real)
            or not np.isfinite(sigma2) or sigma2 <= 0):
        raise ValueError(f"sigma2 must be a positive finite number, got {sigma2!r}")
    arrays = []
    for name, a, nd in (("w", w, 1), ("D", D, 2)):
        a = np.asarray(a)
        if not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating)
                or np.iscomplexobj(a)):
            raise ValueError(f"{name} must contain real or complex numbers, got dtype {a.dtype}")
        if a.ndim != nd or 0 in a.shape:
            raise ValueError(f"{name} must be a non-empty {nd}D array, got shape {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must contain finite values")
        arrays.append(a.astype(np.complex128))
    w, D = arrays
    n_k, K = D.shape
    if w.shape != (n_k,):
        raise ValueError(f"w must have shape ({n_k},) to match D {D.shape}, got {w.shape}")
    if isinstance(k, bool) or not isinstance(k, numbers.Integral) or not 0 <= k < K:
        raise ValueError(f"k must be an integer in [0, {K}), got {k!r}")

    g = np.abs(w.conj() @ D) ** 2                 # |w^H d_ki|^2 for every stream i
    signal = g[k]
    if signal == 0.0:
        return 0.0
    interference = g.sum() - signal
    noise = sigma2 * np.real(w.conj() @ w)
    return float(signal / (interference + noise))

def spectral_efficiency(sinr, tau_p, tau_c):
    for name, v in (("tau_p", tau_p), ("tau_c", tau_c)):
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not np.isfinite(v):
            raise ValueError(f"{name} must be a finite real number, got {v!r}")
    if not 0 <= tau_p < tau_c:
        raise ValueError(f"need 0 <= tau_p < tau_c, got tau_p = {tau_p!r}, tau_c = {tau_c!r}")
    g = np.asarray(sinr)
    if np.iscomplexobj(g) or not (np.issubdtype(g.dtype, np.integer) or np.issubdtype(g.dtype, np.floating)):
        raise ValueError(f"sinr must contain real numbers, got dtype {g.dtype}")
    g = g.astype(np.float64)
    if not np.all(np.isfinite(g)) or np.any(g < 0):
        raise ValueError("sinr must contain finite values >= 0")

    R = (1.0 - tau_p / tau_c) * np.log2(1.0 + g)
    return float(R) if R.ndim == 0 else R

def sum_spectral_efficiency(R):
    R = np.asarray(R)
    if np.iscomplexobj(R) or not (np.issubdtype(R.dtype, np.integer) or np.issubdtype(R.dtype, np.floating)):
        raise ValueError(f"R must contain real numbers, got dtype {R.dtype}")
    if R.ndim != 1 or R.size == 0:
        raise ValueError(f"R must be a non-empty 1D array (K,), got shape {R.shape}")
    R = R.astype(np.float64)
    if not np.all(np.isfinite(R)) or np.any(R < 0):
        raise ValueError("R must contain finite values >= 0")

    return float(R.sum())

def ue_power_consumption(n_k, R_k, C_k, P_sta, P_RF, xi, B, e_sw):
    if isinstance(n_k, bool) or not isinstance(n_k, numbers.Integral) or n_k < 1:
        raise ValueError(f"n_k must be an integer >= 1, got {n_k!r}")
    if isinstance(C_k, bool) or not isinstance(C_k, numbers.Integral) or C_k < 0:
        raise ValueError(f"C_k must be an integer >= 0, got {C_k!r}")
    for name, v, positive in (("R_k", R_k, False), ("P_sta", P_sta, False), ("P_RF", P_RF, False),
                              ("xi", xi, False), ("B", B, True), ("e_sw", e_sw, False)):
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or not np.isfinite(v):
            raise ValueError(f"{name} must be a finite real number, got {v!r}")
        if v < 0 or (positive and v == 0):
            raise ValueError(f"{name} must be {'> 0' if positive else '>= 0'}, got {v!r}")

    return float(P_sta + n_k * P_RF + xi * B * R_k + e_sw * C_k)

def ue_power_violation(P_UE, P_max_UE):
    arrays = []
    for name, a in (("P_UE", P_UE), ("P_max_UE", P_max_UE)):
        a = np.asarray(a)
        if np.iscomplexobj(a) or not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating)):
            raise ValueError(f"{name} must contain real numbers, got dtype {a.dtype}")
        a = a.astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must contain finite values")
        arrays.append(a)
    P, Pmax = arrays
    if np.any(P < 0):
        raise ValueError("P_UE must be >= 0")
    if np.any(Pmax <= 0):
        raise ValueError("P_max_UE must be > 0")
    try:
        v = np.maximum(0.0, P - Pmax)
    except ValueError:
        raise ValueError(f"P_UE shape {P.shape} and P_max_UE shape {Pmax.shape} "
                         "cannot be broadcast together") from None
    return float(v) if v.ndim == 0 else v
