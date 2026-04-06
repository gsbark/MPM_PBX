import taichi as ti

###########################################################
# compute eigenvalue and eigenvectors of 3x3 symmetric matrix
###########################################################
@ti.func
def eig33(A):
  U, sig, V = ti.svd(A)
  for d in ti.static(range(3)):
    eig = (U[0, d] + V[0, d]) * (U[0, d] + V[0, d]) \
        + (U[1, d] + V[1, d]) * (U[1, d] + V[1, d]) \
        + (U[2, d] + V[2, d]) * (U[2, d] + V[2, d])
    if eig <= 1.0e-5:
      sig[d, d] = -sig[d, d]
  return sig, U

###########################################################
#         Matrix exponential
###########################################################
@ti.func
def expm33(A):
  sig, U = eig33(A)
  for d in ti.static(range(3)):
    sig[d, d] = ti.exp(sig[d, d])
  return U @ sig @ U.transpose()

###########################################################
#         Matrix logarithm
###########################################################
@ti.func
def logm33(A):
  sig, U = eig33(A)
  for d in ti.static(range(3)):
    sig[d, d] = ti.log(sig[d, d])
  return U @ sig @ U.transpose()

###########################################################
#         adjugate matrix of 3x3 matrix
###########################################################
@ti.func
def adj33(A):
  B = ti.Matrix.zero(float, 3, 3)
  B[0, 0] = + A[1, 1] * A[2, 2] - A[2, 1] * A[1, 2]
  B[0, 1] = - A[0, 1] * A[2, 2] + A[2, 1] * A[0, 2]
  B[0, 2] = + A[0, 1] * A[1, 2] - A[1, 1] * A[0, 2]
  B[1, 0] = - A[1, 0] * A[2, 2] + A[2, 0] * A[1, 2]
  B[1, 1] = + A[0, 0] * A[2, 2] - A[2, 0] * A[0, 2]
  B[1, 2] = - A[0, 0] * A[1, 2] + A[1, 0] * A[0, 2]
  B[2, 0] = + A[1, 0] * A[2, 1] - A[2, 0] * A[1, 1]
  B[2, 1] = - A[0, 0] * A[2, 1] + A[2, 0] * A[0, 1]
  B[2, 2] = + A[0, 0] * A[1, 1] - A[1, 0] * A[0, 1]
  return B

###########################################################
#         Frobenius norm of 2x2 matrix
###########################################################
@ti.func
def norm22(A):
  A_norm = 0.0
  for i, j in ti.static(ti.ndrange(2, 2)):
    A_norm += A[i, j] * A[i, j]
  return ti.sqrt(A_norm)

###########################################################
#         Frobenius norm of 3x3 matrix
###########################################################
@ti.func
def norm33(A):
  A_norm = 0.0
  for i, j in ti.static(ti.ndrange(3, 3)):
    A_norm += A[i, j] * A[i, j]
  return ti.sqrt(A_norm)

###########################################################
#         A(2, 2) : B(2, 2) -> R
###########################################################
@ti.func
def contract22(A, B):
  AB = 0.0
  for i, j in ti.static(ti.ndrange(2, 2)):
    AB += A[i, j] * B[i, j]
  return AB

###########################################################
#         A(3, 3) : B(3, 3) -> R
###########################################################
@ti.func
def contract33(A, B):
  AB = 0.0
  for i, j in ti.static(ti.ndrange(3, 3)):
    AB += A[i, j] * B[i, j]
  return AB

###########################################################
#                                                         #
#       two-dimensional double contract of                #
#       4th order tensor A and 2nd order tensor B         #
#                                                         #
#          input: A(3, 3), B(2, 2)                        #
#         output: E(2, 2)                                 #
#                                                         #
###########################################################
@ti.func
def contract42_2d(A, B):
  C = ti.Vector.zero(float, 3)
  C[0] = B[0, 0]
  C[1] = B[1, 1]
  C[2] = B[0, 1] + B[1, 0]
  D = A @ C
  E = ti.Matrix.zero(float, 2, 2)
  E[0, 0] = D[0]
  E[0, 1] = D[2]
  E[1, 0] = D[2]
  E[1, 1] = D[1]
  return E

###########################################################
#                                                         #
#       three-dimensional double contract of              #
#       4th order tensor A and 2nd order tensor B         #
#       voigt notation: 11, 22, 33, 12, 13, 23            #
#                                                         #
#                input: A(21), B(3, 3)                    #
#               output: E(3, 3)                           #
#                                                         #
###########################################################
@ti.func
def contract42_3d(A, B):
  C = ti.Vector.zero(float, 6)
  D = ti.Vector.zero(float, 6)
  E = ti.Matrix.zero(float, 3, 3)
  D[0] = B[0, 0]
  D[1] = B[1, 1]
  D[2] = B[2, 2]
  D[3] = B[0, 1] + B[1, 0]
  D[4] = B[0, 2] + B[2, 0]
  D[5] = B[1, 2] + B[2, 1]
  C[0] = A[0]  * D[0] + A[1]  * D[1] + A[2]  * D[2] \
       + A[3]  * D[3] + A[4]  * D[4] + A[5]  * D[5]
  C[1] = A[1]  * D[0] + A[6]  * D[1] + A[7]  * D[2] \
       + A[8]  * D[3] + A[9]  * D[4] + A[10] * D[5]
  C[2] = A[2]  * D[0] + A[7]  * D[1] + A[11] * D[2] \
       + A[12] * D[3] + A[13] * D[4] + A[14] * D[5]
  C[3] = A[3]  * D[0] + A[8]  * D[1] + A[12] * D[2] \
       + A[15] * D[3] + A[16] * D[4] + A[17] * D[5]
  C[4] = A[4]  * D[0] + A[9]  * D[1] + A[13] * D[2] \
       + A[16] * D[3] + A[18] * D[4] + A[19] * D[5]
  C[5] = A[5]  * D[0] + A[10] * D[1] + A[14] * D[2] \
       + A[17] * D[3] + A[19] * D[4] + A[20] * D[5]
  E[0, 0] = C[0]
  E[1, 1] = C[1]
  E[2, 2] = C[2]
  E[0, 1] = C[3]
  E[0, 2] = C[4]
  E[1, 2] = C[5]
  E[1, 0] = C[3]
  E[2, 0] = C[4]
  E[2, 1] = C[5]
  return E

###########################################################
#         3D isotropic elasticity
###########################################################
@ti.func
def elasticity_iso(lam, mu, eps):
  eps_sym = symmetrize(eps)
  eev = eps_sym.trace()
  sigv = (lam + 2.0 * mu / 3.0) * eev
  eed = eps_sym - (eev / 3.0) * ti.Matrix.identity(float, 3)
  sigd = 2.0 * mu * eed
  return sigd + sigv * ti.Matrix.identity(float, 3)

###########################################################
#         symmetrize arbitrary matrix
###########################################################
@ti.func
def symmetrize(A):
  return 0.5 * (A + A.transpose())

###########################################################
#   covariant / contravariant pull-back / push-forward
###########################################################
@ti.func
def covariant_pull_back(A, F):
  return F.transpose() @ A @ F

@ti.func
def contravariant_pull_back(A, F):
  Finv = F.inverse()
  return Finv @ A @ Finv.transpose()

@ti.func
def covariant_push_forward(A, F):
  Finv = F.inverse()
  return Finv.transpose @ A @ Finv

@ti.func
def contravariant_push_forward(A, F):
  return F @ A @ F.transpose()

###########################################################
#   Example:
#     nslip = 6
#     input: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
#    output: 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,  4,  5
###########################################################
@ti.func
def slip_projection(slip, nslip):
  currslip = 0
  if slip >= nslip:
    currslip = slip - nslip
  else:
    currslip = slip
  return currslip

###########################################################
#   Euler angle to rotation matrix
###########################################################
@ti.func
def euler2matrix(phi1, phi, phi2):
  zero = 0.0
  one  = 1.0
  phi1_matrix  = ti.Matrix.zero(float, 3, 3)
  phi_matrix   = ti.Matrix.zero(float, 3, 3)
  phi2_matrix  = ti.Matrix.zero(float, 3, 3)
  euler_matrix = ti.Matrix.zero(float, 3, 3)
#
  cos_phi1 = ti.cos(phi1)
  sin_phi1 = ti.sin(phi1)
  cos_phi  = ti.cos(phi)
  sin_phi  = ti.sin(phi)
  cos_phi2 = ti.cos(phi2)
  sin_phi2 = ti.sin(phi2)
#
  # Assign each element (Miehe and Schroder, 2001)
  # rotation w.r.t. z axis
  phi1_matrix[0, 0] = cos_phi1
  phi1_matrix[0, 1] = sin_phi1
  phi1_matrix[0, 2] = zero
  phi1_matrix[1, 0] = -sin_phi1
  phi1_matrix[1, 1] = cos_phi1
  phi1_matrix[1, 2] = zero
  phi1_matrix[2, 0] = zero
  phi1_matrix[2, 1] = zero
  phi1_matrix[2, 2] = one
#
  # rotation w.r.t. x axis
  phi_matrix[0, 0] = one
  phi_matrix[0, 1] = zero
  phi_matrix[0, 2] = zero
  phi_matrix[1, 0] = zero
  phi_matrix[1, 1] = cos_phi
  phi_matrix[1, 2] = sin_phi
  phi_matrix[2, 0] = zero
  phi_matrix[2, 1] = -sin_phi
  phi_matrix[2, 2] = cos_phi
#
  # rotation w.r.t. z axis
  phi2_matrix[0, 0] = cos_phi2
  phi2_matrix[0, 1] = sin_phi2
  phi2_matrix[0, 2] = zero
  phi2_matrix[1, 0] = -sin_phi2
  phi2_matrix[1, 1] = cos_phi2
  phi2_matrix[1, 2] = zero
  phi2_matrix[2, 0] = zero
  phi2_matrix[2, 1] = zero
  phi2_matrix[2, 2] = one
#
  euler_matrix = phi2_matrix @ phi_matrix @ phi1_matrix
  return euler_matrix.transpose()
