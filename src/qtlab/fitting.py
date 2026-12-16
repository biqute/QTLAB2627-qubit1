# helper function to fit a circle to complex S21 data using Probst et al. (2015)
import numpy as np

def fit_circle_probst(z: np.ndarray, tol: float = 1e-12, max_iter: int = 100):
    """Fit a circle to complex S21 data z = I + jQ using Probst et al. (2015).

    Parameters
    ----------
    z : array_like of complex
        Delay-corrected complex S21 samples (I + 1j * Q).
    tol : float
        Relative convergence tolerance for Newton's method on eta.
    max_iter : int
        Maximum number of Newton iterations.

    Returns
    -------
    z_c : complex
        Fitted circle center xc + 1j * yc.
    r_0 : float
        Fitted circle radius.
    eta_star : float
        Smallest non-negative root of det(M - eta * B) = 0.
    A_star : ndarray, shape (4,)
        Normalized parameter vector [A, B, C, D] satisfying A^T B A = 1.
    """
    z = np.asarray(z, dtype=np.complex128)
    n = z.size
    if n < 4:
        raise ValueError("At least 4 complex data points are required to fit a circle.")

    # Shift to the centroid (x_mean, y_mean) to keep powers x^2, y^2, z^2 well-scaled.
    x_raw = np.real(z)
    y_raw = np.imag(z)
    x_mean = float(np.mean(x_raw))
    y_mean = float(np.mean(y_raw))
    x = x_raw - x_mean
    y = y_raw - y_mean
    z2 = x**2 + y**2

    # -- Build the symmetric 4x4 moment matrix M for F = A^T M A,
    #    where A = [A_coef, B_coef, C_coef, D_coef]^T.
    M = np.array(
        [
            [np.sum(z2**2), np.sum(x * z2), np.sum(y * z2), np.sum(z2)],
            [np.sum(x * z2), np.sum(x**2), np.sum(x * y), np.sum(x)],
            [np.sum(y * z2), np.sum(x * y), np.sum(y**2), np.sum(y)],
            [np.sum(z2), np.sum(x), np.sum(y), float(n)],
        ],
        dtype=np.float64,
    )

    # -- Constraint matrix B such that A^T B A = B_coef^2 + C_coef^2 - 4 * A_coef * D_coef = 1.
    B = np.array(
        [
            [0.0, 0.0, 0.0, -2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    # -- Newton's method starting at eta = 0 to find the smallest non-negative root
    #    of xi(eta) = det(M - eta * B) = 0.
    #    Since d/d(eta) det(M - eta*B) = -det(K) * tr(K^{-1} B),
    #    the Newton update simplifies to eta_{k+1} = eta_k + 1 / tr(K^{-1} B).
    eta = 0.0
    for _ in range(max_iter):
        K = M - eta * B
        sign, _ = np.linalg.slogdet(K)
        if sign == 0:
            break

        tr_kinv_b = float(np.trace(np.linalg.solve(K, B)))
        if abs(tr_kinv_b) < 1e-30:
            break

        eta_next = eta + 1.0 / tr_kinv_b
        if abs(eta_next - eta) <= tol * max(1.0, abs(eta_next)):
            eta = eta_next
            break
        eta = eta_next

    eta_star = float(eta)

    # -- Extract A_star from the null space of K* = M - eta_star * B via SVD
    #    (right singular vector with the smallest singular value).
    K_star = M - eta_star * B
    _, _, Vt = np.linalg.svd(K_star)
    A_vec = Vt[-1, :]

    # Enforce A^T B A = 1 and choose sign so A_coef > 0 (for positive radius).
    quad = float(A_vec.T @ B @ A_vec)
    if quad < 0.0:
        A_vec = -A_vec
        quad = -quad
    if quad <= 0.0:
        raise RuntimeError("Degenerate quadratic constraint A^T B A <= 0.")

    A_star = A_vec / np.sqrt(quad)
    A_coef, B_coef, C_coef, D_coef = A_star

    # If A_coef is negative, flip A_star sign (still satisfies A^T B A = 1).
    if A_coef < 0.0:
        A_star = -A_star
        A_coef, B_coef, C_coef, D_coef = A_star

    if abs(A_coef) < 1e-15:
        raise ValueError("Fit degenerated to a line (A_coef ~ 0).")

    # -- Recover circle center and radius, then shift center back to original coordinates.
    xc_local = -B_coef / (2.0 * A_coef)
    yc_local = -C_coef / (2.0 * A_coef)
    r_0 = 1.0 / (2.0 * A_coef)

    z_c = complex(xc_local + x_mean, yc_local + y_mean)
    return z_c, float(r_0), eta_star, A_star