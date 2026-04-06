import taichi as ti
import utils.taichi_tensor_lib as tt

###########################################################
#   Singular-value-decomposition for crystal plasticity
###########################################################

@ti.data_oriented
class taichi_svd:
  def __init__(self, max_num_threads, n_slip, tol):
    self.max_iter        = 30
    self.max_num_threads = max_num_threads
    self.n_slip          = n_slip
    self.tol             = tol
    self.Gamma           = ti.field(dtype=float)
    self.d_Gamma         = ti.field(dtype=float)
    self.residual        = ti.field(dtype=float)
    self.A = ti.field(dtype=float)
    self.U = ti.field(dtype=float)
    self.S = ti.field(dtype=float)
    self.V = ti.field(dtype=float)
    self.T = ti.field(dtype=float)
#   self.block_1 = ti.root.pointer(ti.i, max_num_threads)
    self.block_1 = ti.root.dense(ti.ij, (max_num_threads, n_slip))
    self.block_2 = self.block_1.dense(ti.k, n_slip)
    self.block_1.place(self.Gamma, self.d_Gamma, self.residual)
    self.block_2.place(self.A, self.U, self.S, self.V, self.T)

  @ti.func
  def reset(self):
    zero  = 0.0
    for thread_id, ii in self.Gamma:
      self.Gamma[thread_id, ii]    = zero
      self.d_Gamma[thread_id, ii]  = zero
      self.residual[thread_id, ii] = zero
    for thread_id, ii, jj in self.S:
      self.A[thread_id, ii, jj] = zero
      self.U[thread_id, ii, jj] = zero
      self.S[thread_id, ii, jj] = zero
      self.V[thread_id, ii, jj] = zero
      self.T[thread_id, ii, jj] = zero

  @ti.func
  def reset_thread(self, thread_id):
    zero  = 0.0
    for ii in range(self.n_slip):
      self.Gamma[thread_id, ii]    = zero
      self.d_Gamma[thread_id, ii]  = zero
      self.residual[thread_id, ii] = zero
    for ii, jj in ti.ndrange(self.n_slip, self.n_slip):
      self.A[thread_id, ii, jj] = zero
      self.U[thread_id, ii, jj] = zero
      self.S[thread_id, ii, jj] = zero
      self.V[thread_id, ii, jj] = zero
      self.T[thread_id, ii, jj] = zero


  @ti.func
  def taichi_svd(self, thread_id, matrix_size):
    # Initialize
    zero  = 0.0
    one   = 1.0
    rots  = 1
    iiter = 0
    for ii, jj in ti.ndrange(self.n_slip, self.n_slip):
      self.S[thread_id, ii, jj] = zero
      self.U[thread_id, ii, jj] = zero
      self.V[thread_id, ii, jj] = zero
      self.T[thread_id, ii, jj] = self.A[thread_id, ii, jj]
    for ii in range(matrix_size):
      self.V[thread_id, ii, ii] = one
      for jj in range(matrix_size):
        self.S[thread_id, ii, ii] += self.A[thread_id, jj, ii] \
                                   * self.A[thread_id, jj, ii]
    # Scanning
    norm_A_sqr = zero
    for ii in range(matrix_size):
      norm_A_sqr += self.S[thread_id, ii, ii]
    tolsigma = self.tol * ti.sqrt(norm_A_sqr)
    while rots >= 1:
      iiter += 1
      if iiter > self.max_iter:
        print(">>> Warning: svd fails to converge to desired resolution...")
        ti.sync()
        break

      rots = 0
      for p in range(matrix_size - 1):
        k = p
        max_sigma = self.S[thread_id, p, p]
        for q in range(p + 1, matrix_size):
          if max_sigma < self.S[thread_id, q, q]:
            max_sigma = self.S[thread_id, q, q]
            k = q
        if k != p:
          self.S[thread_id, p, p], self.S[thread_id, k, k] = \
          self.S[thread_id, k, k], self.S[thread_id, p, p]
          for q in range(matrix_size):
            self.T[thread_id, q, k], self.T[thread_id, q, p] = \
            self.T[thread_id, q, p], self.T[thread_id, q, k]
            self.V[thread_id, q, k], self.V[thread_id, q, p] = \
            self.V[thread_id, q, p], self.V[thread_id, q, k]
        for q in range(p + 1, matrix_size):
          beta = zero
          for t in range(matrix_size):
            beta += self.T[thread_id, t, p] * self.T[thread_id, t, q]
          sigma_pq = self.S[thread_id, p, p] * self.S[thread_id, q, q]
          if sigma_pq > tolsigma and abs(beta) >= self.tol * ti.sqrt(abs(sigma_pq)):
            rots += 1
            alpha = self.S[thread_id, p, p]
            gamma = self.S[thread_id, q, q]
            G, tt = self.taichi_jacobi(alpha, beta, gamma)
            self.S[thread_id, p, p] -= beta * tt
            self.S[thread_id, q, q] += beta * tt
            for t in range(matrix_size):
              vec_A = ti.Vector([self.T[thread_id, t, p], self.T[thread_id, t, q]])
              vec_A = G.transpose() @ vec_A
              self.T[thread_id, t, p] = vec_A[0]
              self.T[thread_id, t, q] = vec_A[1]
              vec_V = ti.Vector([self.V[thread_id, t, p], self.V[thread_id, t, q]])
              vec_V = G.transpose() @ vec_V
              self.V[thread_id, t, p] = vec_V[0]
              self.V[thread_id, t, q] = vec_V[1]
    # Post-processing
    for ii in range(matrix_size):
      max_posit = ii
      max_value = self.S[thread_id, ii, ii]
      for jj in range(ii + 1, matrix_size):
        if self.S[thread_id, jj, jj] > max_value:
          max_posit = jj
          max_value = self.S[thread_id, jj, jj]
      self.S[thread_id, ii, ii], self.S[thread_id, max_posit, max_posit] = \
      self.S[thread_id, max_posit, max_posit], self.S[thread_id, ii, ii]
      for jj in range(matrix_size):
        self.T[thread_id, jj, ii], self.T[thread_id, jj, max_posit] = \
        self.T[thread_id, jj, max_posit], self.T[thread_id, jj, ii]
        self.V[thread_id, jj, ii], self.V[thread_id, jj, max_posit] = \
        self.V[thread_id, jj, max_posit], self.V[thread_id, jj, ii]
    for ii in range(matrix_size):
      for jj in range(matrix_size):
        self.U[thread_id, ii, jj] = self.T[thread_id, ii, jj]
    for k in range(matrix_size):
      if self.S[thread_id, k, k] == 0.0:
        break
      self.S[thread_id, k, k] = ti.sqrt(abs(self.S[thread_id, k, k]))
      for t in range(matrix_size):
        self.U[thread_id, t, k] /= self.S[thread_id, k, k]

  @ti.func
  def taichi_jacobi(self, alpha, beta, gamma):
    one = 1.0
    zero = 0.0
    c = one
    s = zero
    t = zero
    if beta != zero:
      tau = (gamma - alpha) / (2.0 * beta)
      if tau >= zero:
        t = one / (tau + ti.sqrt(one + tau * tau))
      else:
        t = -one / (-tau + ti.sqrt(one + tau * tau))
      c = ti.rsqrt(one + t * t)
      s = t * c
    G = ti.Matrix.zero(float, 2, 2)
    G[0, 0] = c
    G[0, 1] = s
    G[1, 0] = -s
    G[1, 1] = c
    return G, t

  @ti.func
  def taichi_inverse(self, thread_id, p, matrix_size):
    tol_inverse = 1.0e-6
    zero = 0.0
    one  = 1.0
    self.taichi_svd(thread_id, matrix_size)
    for ii in range(matrix_size):
      self.T[thread_id, 0, ii] = self.S[thread_id, ii, ii]
      if self.T[thread_id, 0, ii] / self.S[thread_id, 0, 0] < tol_inverse:
        self.T[thread_id, 1, ii] = zero
      else:
        self.T[thread_id, 1, ii] = one / self.T[thread_id, 0, ii]
      self.T[thread_id, 2, ii] = zero
      self.d_Gamma[thread_id, ii] = zero
    for ii, jj in ti.ndrange(matrix_size, matrix_size):
      self.T[thread_id, 2, jj] += self.U[thread_id, ii, jj] \
                                * self.residual[thread_id, ii]
    for ii in range(matrix_size):
      self.T[thread_id, 2, ii] *= self.T[thread_id, 1, ii]
    for ii, jj in ti.ndrange(matrix_size, matrix_size):
      self.d_Gamma[thread_id, ii] += self.V[thread_id, ii, jj] \
                                   * self.T[thread_id, 2, jj]

###########################################################
#   old version of SVD, not used anymore
###########################################################
  @ti.func
  def taichi_svd_power(self, thread_id, matrix_size):
    zero = 0.0
    for ii, jj in ti.ndrange(self.n_slip, self.n_slip):
      self.U[thread_id, ii, jj] = zero
      self.S[thread_id, ii, jj] = zero
      self.V[thread_id, ii, jj] = zero
    for mm, nn in ti.ndrange(matrix_size, matrix_size):
      self.T[thread_id, mm, nn] = self.A[thread_id, mm, nn]
    for line_id in range(matrix_size):
      # subtract previous eigenvector(s) component(s)
      if line_id >= 1:
        for mm, nn in ti.ndrange(matrix_size, matrix_size):
          self.T[thread_id, mm, nn] -= \
                self.S[thread_id, line_id - 1, line_id - 1] \
              * self.U[thread_id, mm, line_id - 1] \
              * self.V[thread_id, nn, line_id - 1]
      # here also deal with different dimensions, 
      # otherwise shapes don't match for matrix calculus
      self.taichi_svd_power_core(thread_id, matrix_size, line_id)
      for jj in range(matrix_size):
        self.V[thread_id, jj, line_id] = zero
      for mm, nn in ti.ndrange(matrix_size, matrix_size):
        self.V[thread_id, mm, line_id] += \
              self.A[thread_id, nn, mm] \
            * self.U[thread_id, nn, line_id]
      sigma = zero
      for mm in range(matrix_size):
        sigma += self.V[thread_id, mm, line_id] \
               * self.V[thread_id, mm, line_id]
      sigma = ti.sqrt(sigma)
      for mm in range(matrix_size):
        self.V[thread_id, mm, line_id] /= sigma
      self.S[thread_id, line_id, line_id] = sigma

###########################################################
#   old version of SVD, not used anymore
###########################################################
  @ti.func
  def taichi_svd_power_core(self, thread_id, matrix_size, line_id):
    zero = 0.0
    one = 1.0
    sqrt_n_inv = one / ti.sqrt(ti.cast(matrix_size, float))
    for ii in range(matrix_size):
      self.U[thread_id, ii, line_id] = sqrt_n_inv
    ev = zero
    for mm, nn in ti.ndrange(matrix_size, matrix_size):
      ev += self.T[thread_id, mm, nn] \
          * self.U[thread_id, mm, line_id] \
          * self.U[thread_id, nn, line_id]
    for ii in range(matrix_size):
      self.V[thread_id, ii, line_id] = zero
    for mm, nn in ti.ndrange(matrix_size, matrix_size):
      self.V[thread_id, mm, line_id] \
        += self.T[thread_id, mm, nn] \
         * self.U[thread_id, nn, line_id]
    norm_v = zero
    for ii in range(matrix_size):
      norm_v += self.V[thread_id, ii, line_id] \
              * self.V[thread_id, ii, line_id]
    norm_v_inv = one / ti.sqrt(norm_v)
    for ii in range(matrix_size):
      self.V[thread_id, ii, line_id] *= norm_v_inv
    ev_new = zero
    for mm, nn in ti.ndrange(matrix_size, matrix_size):
      ev_new += self.T[thread_id, mm, nn] \
              * self.V[thread_id, mm, line_id] \
              * self.V[thread_id, nn, line_id]
    while abs(ev - ev_new) > self.tol:
      ev = ev_new
      for ii in range(matrix_size):
        self.U[thread_id, ii, line_id] \
        = self.V[thread_id, ii, line_id]
      for ii in range(matrix_size):
        self.V[thread_id, ii, line_id] = zero
      for mm, nn in ti.ndrange(matrix_size, matrix_size):
        self.V[thread_id, mm, line_id] \
          += self.T[thread_id, mm, nn] \
           * self.U[thread_id, nn, line_id]
      norm_v = zero
      for ii in range(matrix_size):
        norm_v += self.V[thread_id, ii, line_id] \
                * self.V[thread_id, ii, line_id]
      norm_v_inv = one / ti.sqrt(norm_v)
      for ii in range(matrix_size):
        self.V[thread_id, ii, line_id] *= norm_v_inv
      ev_new = zero
      for mm, nn in ti.ndrange(matrix_size, matrix_size):
        ev_new += self.T[thread_id, mm, nn] \
                * self.V[thread_id, mm, line_id] \
                * self.V[thread_id, nn, line_id]
    for ii in range(matrix_size):
      self.U[thread_id, ii, line_id] \
      = self.V[thread_id, ii, line_id]
