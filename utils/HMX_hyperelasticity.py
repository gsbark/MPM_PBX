###########################################################
#                                                         #
#       Pressure-dependent hyperelasticity for HMX        #
#                                                         #
#                 written by : RM                         #
#                                                         #
#       voigt notation: 11, 22, 33, 12, 13, 23            #
#         Default unit: MPa, N, g, ms, mm                 #
#                                                         #
###########################################################

import taichi as ti
import utils.taichi_tensor_lib as tt

@ti.data_oriented
class HMX_elasticity_finite:
  def __init__(self,num_points):

    self.num_invariant = 4
    self.num_points = num_points
    self.MM  = ti.Matrix.field(3, 3, dtype=float, shape=(self.num_points,self.num_invariant))
    self.C0  = ti.field(dtype=float, shape=(6, 6))
    self.cto = ti.Vector.field(21, dtype=float, shape=(self.num_points))

  @ti.func
  def initialize(self,p, phi1, phi, phi2):
    # preparation
    zero = 0.0
    one  = 1.0
    pi_180 = 4.0 * ti.atan2(one, one) / 180.0
    beta = 102.689 * pi_180
    rot_matrix = tt.euler2matrix(phi1, phi, phi2)
    # crystal axis
    M1_crystal = ti.Vector([one, zero, zero])
    M3_crystal = ti.Vector([ti.cos(beta), zero, ti.sin(beta)])
    M1 = rot_matrix @ M1_crystal
    M3 = rot_matrix @ M3_crystal
    M2 = M1.cross(M3)
    M1 /= M1.norm()
    M2 /= M2.norm()
    M3 /= M3.norm()
    self.MM[p,0] = M1.outer_product(M1)
    self.MM[p,1] = M2.outer_product(M2)
    self.MM[p,2] = M3.outer_product(M3)
    self.MM[p,3] = tt.symmetrize(M1.outer_product(M3))
    # stiffness matrix at zero pressure
    # store stiffness as two copy
    # > self.C0
    # > self.cto
    C0_ref = self.get_C0_ref()
    self.T4_push_forward(p, C0_ref, rot_matrix)

  @ti.func
  def HMX_elasticity_IJSS_SE(self,p, E33):
    half = 0.5
    # four anisotropic strain invariants
    JJ = ti.Vector.zero(float, self.num_invariant)
    for ii in ti.static(range(self.num_invariant)):
      JJ[ii] = tt.contract33(E33, self.MM[p,ii])
    # isotropic strain invariance
    mu = 120.0
    gp, gpp = self.HMX_elasticity_iso(-0.1 * mu, 0.5 * mu, E33)
    g = half * tt.contract33(gp, E33)
    # temporary variables
    sig0 = tt.contract42_3d(self.cto[p], E33)
    W0 = half * tt.contract33(sig0, E33)

    f, fp, fpp = self.Borja_kernel(JJ)
    I1 = fp[0] * self.MM[p,0] + fp[1] * self.MM[p,1] \
       + fp[2] * self.MM[p,2] + fp[3] * self.MM[p,3]
    I2 = ti.Vector.zero(float, 21)
    for ii in ti.static(range(self.num_invariant)):
      for jj in ti.static(range(self.num_invariant)):
        I2 += fpp[ii, jj] * self.outer_product_224(self.MM[p,ii], self.MM[p,jj])
    W = (f + g) * W0
    Sv = (f + g) * sig0 + W0 * (I1 + gp)
    dSdE = (f + g) * (self.cto[p]) \
         + 2.0 * self.outer_product_224((I1 + gp), sig0) \
         + W0 * (I2 + gpp)
    return Sv, Sv, dSdE

  @staticmethod
  @ti.func
  def get_C0_ref():
    # initial stiffness in crystal configuration
    C11 = 22.96e3
    C22 = 22.61e3
    C33 = 21.68e3
    C44 = 8.647e3
    C55 = 10.404e3
    C66 = 9.535e3
    C12 = 9.19e3
    C13 = 12.32e3
    C23 = 12.37e3
    C15 = -0.42e3
    C25 = 4.48e3
    C35 = 1.86e3
    C46 = 2.248e3
    # construct stiffness matrix at 0 pressure
    C0 = ti.Vector.zero(float, 21)
    C0[0]  = C11
    C0[1]  = C12
    C0[2]  = C13
    C0[4]  = C15
    C0[6]  = C22
    C0[7]  = C23
    C0[9]  = C25
    C0[11] = C33
    C0[13] = C35
    C0[15] = C44
    C0[17] = C46
    C0[18] = C55
    C0[20] = C66
    return C0

  @ti.func
  def T4_push_forward(self,p,C_ref, rot):
    half = 0.5
    R0 = ti.Vector([C_ref[0], C_ref[1], C_ref[2], C_ref[3], C_ref[4], C_ref[5]])
    R1 = ti.Vector([C_ref[1], C_ref[6], C_ref[7], C_ref[8], C_ref[9], C_ref[10]])
    R2 = ti.Vector([C_ref[2], C_ref[7], C_ref[11], C_ref[12], C_ref[13], C_ref[14]])
    R3 = ti.Vector([C_ref[3], C_ref[8], C_ref[12], C_ref[15], C_ref[16], C_ref[17]])
    R4 = ti.Vector([C_ref[4], C_ref[9], C_ref[13], C_ref[16], C_ref[18], C_ref[19]])
    R5 = ti.Vector([C_ref[5], C_ref[10], C_ref[14], C_ref[17], C_ref[19], C_ref[20]])
    self.T2_push_forward(R0, rot)
    self.T2_push_forward(R1, rot)
    self.T2_push_forward(R2, rot)
    self.T2_push_forward(R3, rot)
    self.T2_push_forward(R4, rot)
    self.T2_push_forward(R5, rot)
    C0 = ti.Vector([R0[0], R1[0], R2[0], R3[0], R4[0], R5[0]])
    C1 = ti.Vector([R0[1], R1[1], R2[1], R3[1], R4[1], R5[1]])
    C2 = ti.Vector([R0[2], R1[2], R2[2], R3[2], R4[2], R5[2]])
    C3 = ti.Vector([R0[3], R1[3], R2[3], R3[3], R4[3], R5[3]])
    C4 = ti.Vector([R0[4], R1[4], R2[4], R3[4], R4[4], R5[4]])
    C5 = ti.Vector([R0[5], R1[5], R2[5], R3[5], R4[5], R5[5]])
    self.T2_push_forward(C0, rot)
    self.T2_push_forward(C1, rot)
    self.T2_push_forward(C2, rot)
    self.T2_push_forward(C3, rot)
    self.T2_push_forward(C4, rot)
    self.T2_push_forward(C5, rot)
    # matrix format of stiffness matrix
    for ii in ti.static(range(6)):
      self.C0[ii, 0] = C0[ii]
      self.C0[ii, 1] = C1[ii]
      self.C0[ii, 2] = C2[ii]
      self.C0[ii, 3] = C3[ii]
      self.C0[ii, 4] = C4[ii]
      self.C0[ii, 5] = C5[ii]
    # symmetric format of stiffness matrix
    self.cto[p][0]  = half * (self.C0[0, 0] + self.C0[0, 0])
    self.cto[p][1]  = half * (self.C0[0, 1] + self.C0[1, 0])
    self.cto[p][2]  = half * (self.C0[0, 2] + self.C0[2, 0])
    self.cto[p][3]  = half * (self.C0[0, 3] + self.C0[3, 0])
    self.cto[p][4]  = half * (self.C0[0, 4] + self.C0[4, 0])
    self.cto[p][5]  = half * (self.C0[0, 5] + self.C0[5, 0])
    self.cto[p][6]  = half * (self.C0[1, 1] + self.C0[1, 1])
    self.cto[p][7]  = half * (self.C0[1, 2] + self.C0[2, 1])
    self.cto[p][8]  = half * (self.C0[1, 3] + self.C0[3, 1])
    self.cto[p][9]  = half * (self.C0[1, 4] + self.C0[4, 1])
    self.cto[p][10] = half * (self.C0[1, 5] + self.C0[5, 1])
    self.cto[p][11] = half * (self.C0[2, 2] + self.C0[2, 2])
    self.cto[p][12] = half * (self.C0[2, 3] + self.C0[3, 2])
    self.cto[p][13] = half * (self.C0[2, 4] + self.C0[4, 2])
    self.cto[p][14] = half * (self.C0[2, 5] + self.C0[5, 2])
    self.cto[p][15] = half * (self.C0[3, 3] + self.C0[3, 3])
    self.cto[p][16] = half * (self.C0[3, 4] + self.C0[4, 3])
    self.cto[p][17] = half * (self.C0[3, 5] + self.C0[5, 3])
    self.cto[p][18] = half * (self.C0[4, 4] + self.C0[4, 4])
    self.cto[p][19] = half * (self.C0[4, 5] + self.C0[5, 4])
    self.cto[p][20] = half * (self.C0[5, 5] + self.C0[5, 5])

  @staticmethod
  @ti.func
  def T2_push_forward(T2v: ti.template(), rot):
    half = 0.5
    T2 = ti.Matrix.zero(float, 3, 3)
    T2[0, 0] = T2v[0]
    T2[1, 1] = T2v[1]
    T2[2, 2] = T2v[2]
    T2[0, 1] = T2v[3]
    T2[0, 2] = T2v[4]
    T2[1, 2] = T2v[5]
    T2[1, 0] = T2v[3]
    T2[2, 0] = T2v[4]
    T2[2, 1] = T2v[5]
    RTR = rot @ T2 @ rot.transpose()
    T2v[0] = RTR[0, 0]
    T2v[1] = RTR[1, 1]
    T2v[2] = RTR[2, 2]
    T2v[3] = half * (RTR[0, 1] + RTR[1, 0])
    T2v[4] = half * (RTR[0, 2] + RTR[2, 0])
    T2v[5] = half * (RTR[1, 2] + RTR[2, 1])

  @staticmethod
  @ti.func
  def outer_product_224(A1, A2):
    A = ti.Vector.zero(float, 21)
    A[0]  = A1[0, 0] * A2[0, 0] + A1[0, 0] * A2[0, 0]
    A[1]  = A1[0, 0] * A2[1, 1] + A1[1, 1] * A2[0, 0]
    A[2]  = A1[0, 0] * A2[2, 2] + A1[2, 2] * A2[0, 0]
    A[3]  = A1[0, 0] * A2[0, 1] + A1[0, 1] * A2[0, 0]
    A[4]  = A1[0, 0] * A2[0, 2] + A1[0, 2] * A2[0, 0]
    A[5]  = A1[0, 0] * A2[1, 2] + A1[1, 2] * A2[0, 0]
    A[6]  = A1[1, 1] * A2[1, 1] + A1[1, 1] * A2[1, 1]
    A[7]  = A1[1, 1] * A2[2, 2] + A1[2, 2] * A2[1, 1]
    A[8]  = A1[1, 1] * A2[0, 1] + A1[0, 1] * A2[1, 1]
    A[9]  = A1[1, 1] * A2[0, 2] + A1[0, 2] * A2[1, 1]
    A[10] = A1[1, 1] * A2[1, 2] + A1[1, 2] * A2[1, 1]
    A[11] = A1[2, 2] * A2[2, 2] + A1[2, 2] * A2[2, 2]
    A[12] = A1[2, 2] * A2[0, 1] + A1[0, 1] * A2[2, 2]
    A[13] = A1[2, 2] * A2[0, 2] + A1[0, 2] * A2[2, 2]
    A[14] = A1[2, 2] * A2[1, 2] + A1[1, 2] * A2[2, 2]
    A[15] = A1[0, 1] * A2[0, 1] + A1[0, 1] * A2[0, 1]
    A[16] = A1[0, 1] * A2[0, 2] + A1[0, 2] * A2[0, 1]
    A[17] = A1[0, 1] * A2[1, 2] + A1[1, 2] * A2[0, 1]
    A[18] = A1[0, 2] * A2[0, 2] + A1[0, 2] * A2[0, 2]
    A[19] = A1[0, 2] * A2[1, 2] + A1[1, 2] * A2[0, 2]
    A[20] = A1[1, 2] * A2[1, 2] + A1[1, 2] * A2[1, 2]
    return 0.5 * A

  @staticmethod
  @ti.func
  def HMX_elasticity_iso(lam, mu, Ee):
    two = 2.0
    eps_sym = tt.symmetrize(Ee)
    eev = eps_sym.trace()
    sigv = (lam + two * mu / 3.0) * eev
    eed = eps_sym - (eev / 3.0) * ti.Matrix.identity(float, 3)
    sigd = two * mu * eed
    Se = sigd + sigv * ti.Matrix.identity(float, 3)
    Ce = ti.Vector.zero(float, 21)
    Ce[0]  = lam + two * mu
    Ce[1]  = lam
    Ce[2]  = lam
    Ce[6]  = lam + two * mu
    Ce[7]  = lam
    Ce[11] = lam + two * mu
    Ce[15] = mu
    Ce[18] = mu
    Ce[20] = mu
    return Se, Ce

  @staticmethod
  @ti.func
  def Borja_kernel(JJ):
    bb = ti.Vector([7.0, 0.0, 2.2, 20.0, 15.0, 7.0, 9.0])
    fp = ti.Vector.zero(float, 4)
    f = bb[0] * (JJ[1] + JJ[2]) * (JJ[1] + JJ[2]) \
      + bb[1] * (JJ[0] + JJ[1]) * (JJ[0] + JJ[1]) \
      + bb[2] * (JJ[0] + JJ[2]) * (JJ[0] + JJ[2]) \
      + bb[3] * (JJ[0] - JJ[3]) * (JJ[0] - JJ[3]) \
      + bb[4] * (JJ[1] + JJ[3]) * (JJ[1] + JJ[3]) \
      + bb[5] * (JJ[2] + JJ[3]) * (JJ[2] + JJ[3]) \
      + bb[6] * JJ[0] * JJ[0] + 1.0
    fp[0] = (bb[1] + bb[2] + bb[3] + bb[6])*JJ[0] + bb[1] * JJ[1] + bb[2] * JJ[2] - bb[3] * JJ[3]
    fp[1] = bb[1] * JJ[0] + (bb[0] + bb[1] + bb[4])*JJ[1] + bb[0] * JJ[2] + bb[4] * JJ[3]
    fp[2] = bb[2] * JJ[0] + bb[0] * JJ[1] + (bb[0] + bb[2] + bb[5])*JJ[2] + bb[5] * JJ[3]
    fp[3] = -bb[3] * JJ[0] + bb[4] * JJ[1] + bb[5] * JJ[2] + (bb[3] + bb[4] + bb[5])*JJ[3]
    fpp = ti.Matrix([[bb[1] + bb[2] + bb[3] + bb[6], bb[1], bb[2], - bb[3]], \
                     [bb[1], bb[0] + bb[1] + bb[4], bb[0], bb[4]], \
                     [bb[2], bb[0], bb[0] + bb[2] + bb[5], bb[5]], \
                    [-bb[3], bb[4], bb[5], bb[3] + bb[4] + bb[5]]])
    fp  *= 2.0
    fpp *= 2.0
    return f, fp, fpp
