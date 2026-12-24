"""Linear and Nonlinear solver for the system of equations integrated into JAX."""

import logging
from typing import Dict
import abc
import enum
import functools
import numpy as np
import scipy.sparse as spy_sprs
import scipy.sparse.linalg as spy_linalg
import jax
import jax.numpy as jnp
import jax.experimental.sparse as jax_sprs
from jax.typing import ArrayLike
logger = logging.getLogger(__name__)


class LinearSolvers(enum.Enum):
  """Enumeration of linear solvers."""

  LINALG_SOLVE = enum.auto()
  AMG_CG = enum.auto()
  AMG_BICGSTAB = enum.auto()
  SCIPY_SPARSE = enum.auto()
  PARDISO = enum.auto()
  PETSC = enum.auto()
  JAX_DENSE = enum.auto()
  JAX_TRIDIAGONAL = enum.auto()


def _jacobi_preconditioner(A: spy_sprs.coo_matrix) -> spy_sprs.coo_matrix:
  """
  Computes the Jacobi preconditioner for a sparse matrix A in COO format.

  Args:
    A (coo_matrix): The sparse matrix in COO format.

  Returns:
    coo_matrix: The Jacobi preconditioner in COO format.
  """

  # Extract diagonal elements
  diag_data = A.diagonal()

  # Ensure no zeros on the diagonal (avoid division by zero)
  diag_data[diag_data == 0.0] = 1.0

  diag_idxs = np.arange(A.shape[0])
  # Construct the preconditioner as a diagonal matrix
  M_inv = spy_sprs.coo_matrix((1.0 / diag_data, (diag_idxs, diag_idxs)), shape=A.shape)
  return M_inv


def _petsc_solve(
  A: spy_sprs.csr_matrix, b: ArrayLike, solver_options: Dict
) -> np.ndarray:
  """Solve for u = A^{-1}b using PETSc.

  Args:
    A: A sparse CSR matrix of shape (m,m).
    b: The rhs vector of shape (m,).
    solver_options: A dictionary containing PETSc solver options.

  Returns: The solution vector of shape (m,).
  """
  try:
    from petsc4py import PETSc
  except ImportError as exc:
    raise ImportError("PETSc is the default backend. Install petsc4py, or explicitly "
                      "select LinearSolvers.SCIPY_SPARSE.") from exc
  options = solver_options.get("petsc_solver", {})
  ksp_type = options.get("ksp_type", "preonly")
  pc_type = options.get("pc_type", "lu")
  if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
    raise RuntimeError("Thermal verification requires a real double precision PETSc build")

  A = PETSc.Mat().createAIJ(
    size=A.shape, comm=PETSc.COMM_SELF,
    csr=(
      A.indptr.astype(PETSc.IntType, copy=False),
      A.indices.astype(PETSc.IntType, copy=False),
      A.data,
    ),
  )

  rhs = PETSc.Vec().createSeq(len(b), comm=PETSc.COMM_SELF)
  rhs.setValues(range(len(b)), np.array(b))
  rhs.assemblyBegin()
  rhs.assemblyEnd()
  ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
  ksp.setOperators(A)
  ksp.setType(ksp_type)
  ksp.pc.setType(pc_type)
  ksp.setTolerances(rtol=solver_options.get("rtol", 1e-13),
                    atol=solver_options.get("atol", 1e-14))
  ksp.setFromOptions()
  x = rhs.duplicate()
  try:
    ksp.solve(rhs, x)
    if ksp.getConvergedReason() <= 0:
      raise RuntimeError(f"PETSc solve failed: reason {ksp.getConvergedReason()}")
    return x.getArray().copy()
  finally:
    x.destroy()
    ksp.destroy()
    rhs.destroy()
    A.destroy()


def solve(
  A: jax_sprs.BCOO,
  b: jnp.ndarray,
  params: Dict = None,
  u0: jnp.ndarray = None,
) -> jnp.ndarray:
  """Solve for u = A^{-1}b with PETSc by default and implicit JAX derivatives.
  Args:
    A: A sparse BCOO matrix of shape (m,m)
    b: The rhs vector of shape (m,).
    params: Additional parameters for the solver.
    u0: The initial guess for the solution of shape (m,).
  Returns:
    The solution vector of shape (m,).
  """

  params = {"solver": LinearSolvers.PETSC, **(params or {})}

  if params["solver"] == LinearSolvers.JAX_DENSE:
    # Small meshes can keep the primal and batched transpose solves in JAX.
    return jnp.linalg.solve(A.todense(), b).reshape(-1)

  if params["solver"] == LinearSolvers.JAX_TRIDIAGONAL:
    # This option requires a tridiagonal operator, including in transpose solves.
    row, col = A.indices.T
    bands = jnp.zeros((3, len(b)), dtype=b.dtype).at[col-row+1, row].add(A.data)
    return jax.lax.linalg.tridiagonal_solve(*bands, b[:, None])[:, 0]

  def mv(u):
    return A @ u

  def solver_wrapper(A, b):
    A_sp = spy_sprs.coo_matrix(
      (jax.lax.stop_gradient(A.data), (A.indices[:, 0], A.indices[:, 1])), shape=A.shape
    )
    b = jax.lax.stop_gradient(b)

    if params["solver"] == LinearSolvers.AMG_CG:
      import pyamg
      M = _jacobi_preconditioner(A_sp)
      x, info = pyamg.krylov.cg(A_sp, b, tol=params["rtol"], x0=u0, M=M)
      if info != 0:
        raise RuntimeError(f"AMG CG failed: {info}")

    elif params["solver"] == LinearSolvers.AMG_BICGSTAB:
      import pyamg
      M = _jacobi_preconditioner(A_sp)
      x, info = pyamg.krylov.bicgstab(A_sp, b, tol=params["rtol"], x0=u0, M=M)
      if info != 0:
        raise RuntimeError(f"AMG BiCGSTAB failed: {info}")

    elif params["solver"] == LinearSolvers.SCIPY_SPARSE:
      x = spy_linalg.spsolve(A_sp.tocsr(), b)

    elif params["solver"] == LinearSolvers.LINALG_SOLVE:
      x = np.linalg.solve(A_sp.toarray(), b)

    elif params["solver"] == LinearSolvers.PARDISO:
      import pypardiso
      x = pypardiso.spsolve(A_sp.tocsr(), np.asarray(b))

    elif params["solver"] == LinearSolvers.PETSC:
      x = _petsc_solve(A_sp.tocsr(), np.asarray(b), params)

    else:
      raise ValueError("Invalid solver type")

    if not np.all(np.isfinite(x)):
      raise RuntimeError("Linear solve returned non-finite values")
    return np.asarray(x, dtype=b.dtype).reshape(b.shape)

  result_shape = jax.ShapeDtypeStruct(b.shape, b.dtype)

  def cust_fwd_solver(mv, b):
    return jax.pure_callback(solver_wrapper, result_shape, A, b)

  def cust_bwd_solver(mv, b):
    return jax.pure_callback(solver_wrapper, result_shape, A.T, b)

  sol = jax.lax.custom_linear_solve(
    mv, b, solve=cust_fwd_solver, transpose_solve=cust_bwd_solver
  )
  return sol.reshape(-1)


class NonlinearProblem(abc.ABC):
  """Base class for the nonlinear problems."""

  def __init__(self, solver_settings: dict):
    """Initializes the nonlinear problem with solver settings.

    Args:
      solver_settings: Dictionary containing the solver settings.
    """
    self.solver_settings = solver_settings

  @abc.abstractmethod
  def get_residual_and_tangent_stiffness(
    self, x: jax.Array, *params
  ) -> tuple[jax.Array, jax.Array]:
    """Base class function for computing the residual and tangent stiffness matrix.
    The function takes as arguments (x0, *params) where x0 is the current guess
    of the solution and *params are the additional parameters.

    Returns:
      res: An array of (num_dofs,) containing the residual.
      K: A sparse matrix of size (num_dofs, num_dofs) containing the tangent
        stiffness matrix.
    """
    pass


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def newton_raphson_solve(
  problem: NonlinearProblem,
  x0: jnp.ndarray,
  *params,
) -> jnp.ndarray:
  """Nonlinear solver using Newton's method.

  Args:
    problem: The function to compute the residual.
    x0: Array of (n,) of the initial guess.
    *params: Additional parameters for the residual and jacobian functions.

  Returns: Array of (n,) of the solution.
  """
  return newton_raphson_solve_with_info(problem, x0, *params)[0]


def newton_raphson_solve_with_info(problem, x0, *params):
  """Shared Newton loop; return solution, updated residual norm and update count.

  Failure is raised under JIT as well as eager execution. The ordinary solve
  above retains the reference code's implicit differentiation rule.
  """
  ctr = 0
  res, tangent = problem.get_residual_and_tangent_stiffness(x0, *params)
  init_res_norm = jax.lax.stop_gradient(jnp.linalg.norm(res))
  state = (x0, init_res_norm, ctr)

  settings = problem.solver_settings["nonlinear"]
  # The residual cannot be smaller than floating-point evaluation error in
  # J*x. Account for that scale, especially for absolute Kelvin temperatures.
  abs_tangent = jax_sprs.BCOO((jnp.abs(tangent.data), tangent.indices), shape=tangent.shape)
  roundoff = settings.get("roundoff_factor", 8.) * jnp.finfo(x0.dtype).eps * jnp.linalg.norm(abs_tangent @ jnp.abs(x0))
  tolerance = jnp.maximum(settings.get("atol", 1e-13) + settings["threshold"] * init_res_norm,
                          jax.lax.stop_gradient(roundoff))

  def cond_fn(state):
    x, res_norm, ctr = state
    cond_iter = ctr < settings["max_iter"]
    cond_res = res_norm > tolerance
    if hasattr(problem, "energy_converged"):
      cond_res |= ~problem.energy_converged(x, *params)
    return cond_iter & cond_res

  def body_fn(state):
    x0, res_norm, ctr = state
    residual, jacobian = problem.get_residual_and_tangent_stiffness(x0, *params)

    delta = solve(jacobian, residual, params=problem.solver_settings["linear"])
    if settings.get("line_search", False):
      # Backtracking rejects out-of-range material evaluations, never clips T.
      norm0 = jnp.linalg.norm(residual)
      def trial(alpha):
        candidate = x0 - alpha * delta
        r, _ = problem.get_residual_and_tangent_stiffness(candidate, *params)
        norm = jnp.linalg.norm(r)
        valid = problem.is_admissible(candidate, *params) if hasattr(problem, "is_admissible") else True
        good = valid & jnp.isfinite(norm) & ((norm <= (1 - 1e-4 * alpha) * norm0) | (norm <= tolerance))
        return norm, good
      norm, good = trial(1.)
      def backtrack(state):
        alpha, _, _, count = state
        alpha *= .5
        norm, good = trial(alpha)
        return alpha, norm, good, count + 1
      alpha, _, good, _ = jax.lax.while_loop(
          lambda state: (~state[2]) & (state[3] < 24), backtrack,
          (jnp.array(1.), norm, good, jnp.array(0)))
      x0 = jnp.where(good, x0 - alpha * delta, jnp.full_like(x0, jnp.nan))
    else:
      x0 -= delta
    updated_residual, _ = problem.get_residual_and_tangent_stiffness(x0, *params)
    res_norm = jax.lax.stop_gradient(jnp.linalg.norm(updated_residual))
    ctr += 1

    return (x0, res_norm, ctr)

  x0, res_norm, ctr = jax.lax.while_loop(cond_fn, body_fn, state)
  energy_ok = problem.energy_converged(x0, *params) if hasattr(problem, "energy_converged") else True
  def check(norm, tol, energy_ok):
    if not np.isfinite(norm) or norm > tol or not energy_ok:
      raise RuntimeError(f"Newton did not converge: residual {norm}, tolerance {tol}, energy converged {energy_ok}")
  jax.debug.callback(check, res_norm, tolerance, energy_ok)
  return x0, res_norm, ctr


@newton_raphson_solve.defjvp
def solve_jvp(
  problem: NonlinearProblem,
  primals: tuple[jnp.ndarray, ...],
  tangents: tuple[jnp.ndarray, ...],
) -> tuple[jnp.ndarray, jnp.ndarray]:
  x0, *params = primals
  _, *dparams = tangents

  x = newton_raphson_solve(problem, x0, *params)
  _, df_dp, jacobian = jax.jvp(
    problem.get_residual_and_tangent_stiffness,
    (x, *params),
    (jnp.zeros_like(x), *dparams),
    has_aux=True,
  )
  jinvv_dfdp = solve(jacobian, -df_dp, params=problem.solver_settings["linear"])

  return x, jinvv_dfdp


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def modified_newton_raphson_solve(
  problem: NonlinearProblem,
  x0: jnp.ndarray,
  *params,
) -> jnp.ndarray:
  ctr = 0
  init_res, _ = problem.get_residual_and_tangent_stiffness(x0, *params)
  init_res_norm = jax.lax.stop_gradient(jnp.linalg.norm(init_res))
  state = (x0, init_res_norm, ctr)
  settings = problem.solver_settings["nonlinear"]

  def cond_fn(state):
    _, res_norm, ctr = state
    cond_iter = ctr < settings["max_iter"]
    cond_res = res_norm > settings["threshold"] * init_res_norm
    return cond_iter & cond_res

  def body_fn(state):
    x0, _, ctr = state
    # current step
    residual, jacobian = problem.get_residual_and_tangent_stiffness(x0, *params)

    res_norm_curr = jax.lax.stop_gradient(jnp.linalg.norm(residual))
    delta_x = solve(jacobian, residual, params=problem.solver_settings["linear"])

    # half step
    x0_half_step = x0 - 0.5 * delta_x
    residual_half_step, _ = problem.get_residual_and_tangent_stiffness(
      x0_half_step, *params
    )
    res_norm_half_step = jax.lax.stop_gradient(jnp.linalg.norm(residual_half_step))

    # full step
    x0_full_step = x0 - delta_x
    residual_full_step, _ = problem.get_residual_and_tangent_stiffness(
      x0_full_step, *params
    )
    res_norm_full_step = jax.lax.stop_gradient(jnp.linalg.norm(residual_full_step))

    lam = (3 * res_norm_curr + res_norm_full_step - 4 * res_norm_half_step) / (
      4 * res_norm_curr + 4 * res_norm_full_step - 8 * res_norm_half_step
    )
    lam = jnp.clip(lam, max=1.0, min=0.01)
    x0 = x0 - lam * delta_x

    ctr += 1
    return (x0, res_norm_curr, ctr)

  x0, res_norm, ctr = jax.lax.while_loop(cond_fn, body_fn, state)
  jax.debug.callback(
    lambda ctr, res: logger.debug(f"NR converged in {ctr} iters with res_norm = {res}"),
    ctr,
    res_norm,
  )
  return x0


@modified_newton_raphson_solve.defjvp
def solve_jvp(  # noqa: F811
  problem: NonlinearProblem,
  primals: tuple[jnp.ndarray, ...],
  tangents: tuple[jnp.ndarray, ...],
) -> tuple[jnp.ndarray, jnp.ndarray]:
  x0, *params = primals
  _, *dparams = tangents

  x = modified_newton_raphson_solve(problem, x0, *params)
  _, df_dp, jacobian = jax.jvp(
    problem.get_residual_and_tangent_stiffness,
    (x, *params),
    (jnp.zeros_like(x), *dparams),
    has_aux=True,
  )
  jinvv_dfdp = solve(jacobian, -df_dp, params=problem.solver_settings["linear"])

  return x, jinvv_dfdp
