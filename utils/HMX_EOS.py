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
  def __init__(self):
    self.V0  = 1.0e6 / 1.900e3
    self.cv  = 2359.0
    self.a   = 1.1
    self.b   = -0.2
    self.K0  = 16.5e3
    self.K0p = 8.7
    self.G   = 10.0e3

  @ti.func
  def initialize(self, phi1, phi, phi2):
    zero = 0.0

  @ti.func
  def HMX_elasticity_IJSS_SE(self, E33, energy):
    # frequently used constants
    R12 = 0.5
    R13 = 1.0 / 3.0
    R23 = 2.0 / 3.0
    R2  = 2.0

    # stress update
    C33     = R2 * E33 + ti.Matrix.identity(float, 3)
    Jdet    = ti.sqrt(C33.determinant())
    J23     = pow(Jdet, -R23)
    Cinv    = C33.inverse()
    pp, dp, ec = self.EOS_update(Jdet, energy)
    up, upp = -pp, -dp
    S_p     = Jdet * up * Cinv
    S_dev   = J23 * (self.G * ti.Matrix.identity(float, 3) \
            - R13 * self.G * C33.trace() * Cinv)
    S33     = S_p + S_dev

    # stiffness update
    dSdE = ti.Vector.zero(float, 21)

    # stiff 0
    IC_inv = R12 * Cinv[0, 0] * Cinv[0, 0] \
           + R12 * Cinv[0, 0] * Cinv[0, 0]
    Cinv_Cinv = Cinv[0, 0] * Cinv[0, 0]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[0, 0] \
              - R23 * Cinv[0, 0] * S_dev[0, 0] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[0]  = stiff_dev + stiff_vol
    dSdE[0]  = stiff_dev

    # stiff 1
    IC_inv = R12 * Cinv[0, 1] * Cinv[0, 1] \
           + R12 * Cinv[0, 1] * Cinv[0, 1]
    Cinv_Cinv = Cinv[0, 0] * Cinv[1, 1]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[1, 1] \
              - R23 * Cinv[0, 0] * S_dev[1, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[1]  = stiff_dev + stiff_vol
    dSdE[1]  = stiff_dev

    # stiff 2
    IC_inv = R12 * Cinv[0, 2] * Cinv[0, 2] \
           + R12 * Cinv[0, 2] * Cinv[0, 2]
    Cinv_Cinv = Cinv[0, 0] * Cinv[2, 2]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[2, 2] \
              - R23 * Cinv[0, 0] * S_dev[2, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[2]  = stiff_dev + stiff_vol
    dSdE[2]  = stiff_dev

    # stiff 3
    IC_inv = R12 * Cinv[0, 0] * Cinv[0, 1] \
           + R12 * Cinv[0, 1] * Cinv[0, 0]
    Cinv_Cinv = Cinv[0, 0] * Cinv[0, 1]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[0, 1] \
              - R23 * Cinv[0, 0] * S_dev[0, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[3]  = stiff_dev + stiff_vol
    dSdE[3]  = stiff_dev

    # stiff 4
    IC_inv = R12 * Cinv[0, 0] * Cinv[0, 2] \
           + R12 * Cinv[0, 2] * Cinv[0, 0]
    Cinv_Cinv = Cinv[0, 0] * Cinv[0, 2]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[0, 2] \
              - R23 * Cinv[0, 0] * S_dev[0, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[4]  = stiff_dev + stiff_vol
    dSdE[4]  = stiff_dev

    # stiff 5
    IC_inv = R12 * Cinv[0, 1] * Cinv[0, 2] \
           + R12 * Cinv[0, 2] * Cinv[0, 1]
    Cinv_Cinv = Cinv[0, 0] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[0, 0] * Cinv[1, 2] \
              - R23 * Cinv[0, 0] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[5]  = stiff_dev + stiff_vol
    dSdE[5]  = stiff_dev

    # stiff 6
    IC_inv = R12 * Cinv[1, 1] * Cinv[1, 1] \
           + R12 * Cinv[1, 1] * Cinv[1, 1]
    Cinv_Cinv = Cinv[1, 1] * Cinv[1, 1]
    stiff_dev = -R23 * S_dev[1, 1] * Cinv[1, 1] \
              - R23 * Cinv[1, 1] * S_dev[1, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[6]  = stiff_dev + stiff_vol
    dSdE[6]  = stiff_dev

    # stiff 7
    IC_inv = R12 * Cinv[1, 2] * Cinv[1, 2] \
           + R12 * Cinv[1, 2] * Cinv[1, 2]
    Cinv_Cinv = Cinv[1, 1] * Cinv[2, 2]
    stiff_dev = -R23 * S_dev[1, 1] * Cinv[2, 2] \
              - R23 * Cinv[1, 1] * S_dev[2, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[7]  = stiff_dev + stiff_vol
    dSdE[7]  = stiff_dev

    # stiff 8
    IC_inv = R12 * Cinv[1, 0] * Cinv[1, 1] \
           + R12 * Cinv[1, 1] * Cinv[1, 0]
    Cinv_Cinv = Cinv[1, 1] * Cinv[0, 1]
    stiff_dev = -R23 * S_dev[1, 1] * Cinv[0, 1] \
              - R23 * Cinv[1, 1] * S_dev[0, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[8]  = stiff_dev + stiff_vol
    dSdE[8]  = stiff_dev

    # stiff 9
    IC_inv = R12 * Cinv[1, 0] * Cinv[1, 2] \
           + R12 * Cinv[1, 2] * Cinv[1, 0]
    Cinv_Cinv = Cinv[1, 1] * Cinv[0, 2]
    stiff_dev = -R23 * S_dev[1, 1] * Cinv[0, 2] \
              - R23 * Cinv[1, 1] * S_dev[0, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[9]  = stiff_dev + stiff_vol
    dSdE[9]  = stiff_dev

    # stiff 10
    IC_inv = R12 * Cinv[1, 1] * Cinv[1, 2] \
           + R12 * Cinv[1, 2] * Cinv[1, 1]
    Cinv_Cinv = Cinv[1, 1] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[1, 1] * Cinv[1, 2] \
              - R23 * Cinv[1, 1] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[10]  = stiff_dev + stiff_vol
    dSdE[10]  = stiff_dev

    # stiff 11
    IC_inv = R12 * Cinv[2, 2] * Cinv[2, 2] \
           + R12 * Cinv[2, 2] * Cinv[2, 2]
    Cinv_Cinv = Cinv[2, 2] * Cinv[2, 2]
    stiff_dev = -R23 * S_dev[2, 2] * Cinv[2, 2] \
              - R23 * Cinv[2, 2] * S_dev[2, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[11]  = stiff_dev + stiff_vol
    dSdE[11]  = stiff_dev

    # stiff 12
    IC_inv = R12 * Cinv[2, 0] * Cinv[2, 1] \
           + R12 * Cinv[2, 1] * Cinv[2, 0]
    Cinv_Cinv = Cinv[2, 2] * Cinv[0, 1]
    stiff_dev = -R23 * S_dev[2, 2] * Cinv[0, 1] \
              - R23 * Cinv[2, 2] * S_dev[0, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[12]  = stiff_dev + stiff_vol
    dSdE[12]  = stiff_dev

    # stiff 13
    IC_inv = R12 * Cinv[2, 0] * Cinv[2, 2] \
           + R12 * Cinv[2, 2] * Cinv[2, 0]
    Cinv_Cinv = Cinv[2, 2] * Cinv[0, 2]
    stiff_dev = -R23 * S_dev[2, 2] * Cinv[0, 2] \
              - R23 * Cinv[2, 2] * S_dev[0, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[13]  = stiff_dev + stiff_vol
    dSdE[13]  = stiff_dev

    # stiff 14
    IC_inv = R12 * Cinv[2, 1] * Cinv[2, 2] \
           + R12 * Cinv[2, 2] * Cinv[2, 1]
    Cinv_Cinv = Cinv[2, 2] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[2, 2] * Cinv[1, 2] \
              - R23 * Cinv[2, 2] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[14]  = stiff_dev + stiff_vol
    dSdE[14]  = stiff_dev

    # stiff 15
    IC_inv = R12 * Cinv[0, 0] * Cinv[1, 1] \
           + R12 * Cinv[0, 1] * Cinv[1, 0]
    Cinv_Cinv = Cinv[0, 1] * Cinv[0, 1]
    stiff_dev = -R23 * S_dev[0, 1] * Cinv[0, 1] \
              - R23 * Cinv[0, 1] * S_dev[0, 1] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[15]  = stiff_dev + stiff_vol
    dSdE[15]  = stiff_dev

    # stiff 16
    IC_inv = R12 * Cinv[0, 0] * Cinv[1, 2] \
           + R12 * Cinv[0, 2] * Cinv[1, 0]
    Cinv_Cinv = Cinv[0, 1] * Cinv[0, 2]
    stiff_dev = -R23 * S_dev[0, 1] * Cinv[0, 2] \
              - R23 * Cinv[0, 1] * S_dev[0, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[16]  = stiff_dev + stiff_vol
    dSdE[16]  = stiff_dev

    # stiff 17
    IC_inv = R12 * Cinv[0, 1] * Cinv[1, 2] \
           + R12 * Cinv[0, 2] * Cinv[1, 1]
    Cinv_Cinv = Cinv[0, 1] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[0, 1] * Cinv[1, 2] \
              - R23 * Cinv[0, 1] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[17]  = stiff_dev + stiff_vol
    dSdE[17]  = stiff_dev

    # stiff 18
    IC_inv = R12 * Cinv[0, 0] * Cinv[2, 2] \
           + R12 * Cinv[0, 2] * Cinv[2, 0]
    Cinv_Cinv = Cinv[0, 2] * Cinv[0, 2]
    stiff_dev = -R23 * S_dev[0, 2] * Cinv[0, 2] \
              - R23 * Cinv[0, 2] * S_dev[0, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[18]  = stiff_dev + stiff_vol
    dSdE[18]  = stiff_dev

    # stiff 19
    IC_inv = R12 * Cinv[0, 1] * Cinv[2, 2] \
           + R12 * Cinv[0, 2] * Cinv[2, 1]
    Cinv_Cinv = Cinv[0, 2] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[0, 2] * Cinv[1, 2] \
              - R23 * Cinv[0, 2] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[19]  = stiff_dev + stiff_vol
    dSdE[19]  = stiff_dev

    # stiff 20
    IC_inv = R12 * Cinv[1, 1] * Cinv[2, 2] \
           + R12 * Cinv[1, 2] * Cinv[2, 1]
    Cinv_Cinv = Cinv[1, 2] * Cinv[1, 2]
    stiff_dev = -R23 * S_dev[1, 2] * Cinv[1, 2] \
              - R23 * Cinv[1, 2] * S_dev[1, 2] \
              + R23 * J23 * self.G * C33.trace() \
              * (IC_inv - R13 * Cinv_Cinv)
    stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
              + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
    # dSdE[20]  = stiff_dev + stiff_vol
    dSdE[20]  = stiff_dev

    return S33, S_dev, dSdE

# @ti.func
# def HMX_stiff_update(self, ii, jj, kk, ll, C33, Cinv, \
#                      S_dev, J23, up, upp, Jdet):
#   R12 = 0.5
#   R13 = 1.0 / 3.0
#   R23 = 2.0 / 3.0
#   R2  = 2.0
#   IC_inv = R12 * Cinv[ii, kk] * Cinv[jj, ll] \
#          + R12 * Cinv[ii, ll] * Cinv[jj, kk]
#   Cinv_Cinv = Cinv[ii, jj] * Cinv[kk, ll]
#   stiff_dev = -R23 * S_dev[ii, jj] * Cinv[kk, ll] \
#             - R23 * Cinv[ii, jj] * S_dev[kk, ll] \
#             + R23 * J23 * self.G * C33.trace() \
#             * (IC_inv - R13 * Cinv_Cinv)
#   stiff_vol = upp * Jdet * Jdet * Cinv_Cinv \
#             + up * Jdet * (Cinv_Cinv - R2 * IC_inv)
#   return stiff_dev + stiff_vol

  @ti.func
  def EOS_update(self, Jdet, energy):
    R32 = 1.5
    R34 = 0.75
    R13 =  1.0 / 3.0
    R23 =  2.0 / 3.0
    R43 =  4.0 / 3.0
    R53 =  5.0 / 3.0
    R73 =  7.0 / 3.0
    R83 =  8.0 / 3.0
    R03 = 10.0 / 3.0
    one = 1.0
    two = 2.0
    three = 3.0
    four = 4.0
    half = 0.5
    k_a = R32 * self.K0
    k_b = R34 * (self.K0p - four)
    Vn1 = Jdet * self.V0
    Gamma = self.a + self.b * Jdet
    pc = k_a * (pow(Jdet, -R73) - pow(Jdet, -R53)) \
       * (one + k_b * (pow(Jdet, -R23) - one))
    pc_int = self.V0 * (k_a * (one - k_b) \
           * (R32 * pow(Jdet, -R23) - R34 * pow(Jdet, -R43)) \
           + k_a * k_b * (R34 * pow(Jdet, -R43) - half * pow(Jdet, -two))) \
           - self.V0 * (R34 * k_a - half * k_a * k_b)
    dpc = -(R73) * k_a * (one - two * k_b) * pow(Jdet, -R03) \
        + (R53) * k_a * (one - k_b) * pow(Jdet, -R83) \
        - three * k_a * k_b * pow(Jdet, -four)
    ec = - pc_int
    pn1 = pc + (Gamma / Vn1) * (energy - ec)
    dp_dJ = dpc - self.V0 * (self.a * (energy - ec) / (Vn1 * Vn1) \
          - (Gamma / Vn1) * pc)
    return pn1, dp_dJ, ec
