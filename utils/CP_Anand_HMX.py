###########################################################
#                                                         #
#     Pressure-dependent crystal plasticity for HMX       #
#                                                         #
#                 written by : RM                         #
#                                                         #
#       voigt notation: 11, 22, 33, 12, 13, 23            #
#         Default unit: MPa, N, g, ms, mm                 #
#                                                         #
###########################################################

import taichi as ti
import utils.taichi_tensor_lib as tt
import utils.HMX_hyperelasticity as he_hyper
import utils.HMX_EOS as he_EOS
import utils.taichi_svd as ts

@ti.data_oriented
class CP_Anand:
###########################################################
#                                                         #
#          Initialization in Python environment           #
#                                                         #
###########################################################
  def __init__(self, n_particles, taichi_num_threads):
    self.fail_flag  = ti.field(dtype=int, shape=())
    # numerical parameters
    self.max_iter   = 15
    self.tol        = 1.0e-8
    # material parameters of crystal plasticity
    self.CP_hab     = 10.0
    # temperature
    CP_rho0         = 1.9e-3
    CP_TQ           = 0.85
    # specific heat (energy per mass per temperature)
    CP_cv           = 2.359e3
    self.rho_cv     = CP_TQ / (CP_rho0 * CP_cv)
    self.Tm0        = 551.0
    self.Tma        = 305.0
    self.Tmc        = 1.0 / 3.27
    self.Tr         = 298.0
    self.CP_M       = 3.0
    # Euler angle (radius, not angle)
    self.CP_phi1    = 0.0
    self.CP_Phi     = 0.0
    self.CP_phi2    = 0.0
    self.nslip      = 6
    self.n_particles= n_particles

    # pressure-dependent elasticity
    self.elasticity = he_hyper.HMX_elasticity_finite(n_particles)
    # self.elasticity = he_EOS.HMX_elasticity_finite()

    self.slip_normal = ti.Vector.field(3, dtype=float, shape=self.nslip)
    self.slip_direct = ti.Vector.field(3, dtype=float, shape=self.nslip)
    self.P_Schmid = ti.Matrix.field(3, 3, dtype=float, shape=(n_particles,2*self.nslip))

    # SNodeTree for data storage
    # SNodeTree for internal variables independent of n_slip
    CP_props = ti.root.dense(ti.i, n_particles)
    # SNodeTree for internal variables proportional to n_slip
    CP_slip  = CP_props.dense(ti.j, self.nslip)

    # Plastic deformation gradient
    self.Fp_n1 = ti.Matrix.field(3, 3, dtype=float)
    self.Fp_n = ti.Matrix.field(3, 3, dtype=float)
    # Temperature
    self.T_n = ti.field(dtype=float)
    self.T_n1 = ti.field(dtype=float)
    # Internal energy
    self.energy_n = ti.field(dtype=float)
    self.energy_n1 = ti.field(dtype=float)
    # Dissipation
    self.dissipation_n  = ti.field(dtype=float)
    self.dissipation_n1 = ti.field(dtype=float)
    # Accumulated shear strain
    self.Gamma_n1 = ti.field(dtype=float)
    self.Gamma_n  = ti.field(dtype=float)
    # Flag for melting to avoid consolidation
    self.is_melt = ti.field(dtype=int)
    # Number of active slip systems
    self.old_active_size = ti.field(dtype=int)
    self.new_active_size = ti.field(dtype=int)
    # Store in SNodeTree
    CP_props.place(self.Fp_n1, self.Fp_n, self.T_n, self.T_n1, \
                   self.energy_n, self.energy_n1, self.Gamma_n1, self.Gamma_n, \
                   self.dissipation_n, self.dissipation_n1, \
                   self.old_active_size, self.new_active_size, self.is_melt)

    self.old_active_set = ti.field(dtype=int)
    self.new_active_set = ti.field(dtype=int)
    CP_slip.place(self.old_active_set, self.new_active_set)

    self.CP_svd = ts.taichi_svd(taichi_num_threads, self.nslip, 1.0e-12)

###########################################################
#                                                         #
#     Initialize SNodeTree in TaiChi environment          #
#                                                         #
###########################################################
  @ti.func
  def CP_Anand_init(self,rotations):
    zero = 0.0
    # reset SVD solver
    self.CP_svd.reset()
    self.fail_flag[None] = 0
    # initialize elasticity model
    #self.elasticity.initialize(self.CP_phi1, self.CP_Phi, self.CP_phi2)
    # initialize HMX slip direction
    self.slip_direct[0] = ti.Vector([0.0885, 0.8062, -0.5850])
    self.slip_direct[1] = ti.Vector([1.0, 0.0, 0.0])
    self.slip_direct[2] = ti.Vector([0.7137, 0.0, -0.7005])
    self.slip_direct[3] = ti.Vector([0.0, 1.0, 0.0])
    self.slip_direct[4] = ti.Vector([-0.0885, 0.8062, 0.5850])
    self.slip_direct[5] = ti.Vector([0.5135, 0.6945, -0.5040])
    # initialize HMX slip system normal direction
    self.slip_normal[0] = ti.Vector([0.0, 0.5873, 0.8093])
    self.slip_normal[1] = ti.Vector([0.0, 0.5873, 0.8093])
    self.slip_normal[2] = ti.Vector([0.7005, 0.0, 0.7137])
    self.slip_normal[3] = ti.Vector([0.7005, 0.0, 0.7137])
    self.slip_normal[4] = ti.Vector([0.0, 0.5873, -0.8093])
    self.slip_normal[5] = ti.Vector([0.0, 0.5873, 0.8093])
    # slip system dependent yield stress and hardening moduli
    for p in range(self.n_particles):
      self.elasticity.initialize(p,rotations[p,0], rotations[p,0], rotations[p,0])
      self.Fp_n1[p]           = ti.Matrix.identity(float, 3)
      self.Fp_n[p]            = ti.Matrix.identity(float, 3)
      self.T_n[p]             = self.Tr
      self.T_n1[p]            = self.Tr
      self.energy_n[p]        = zero
      self.energy_n1[p]       = zero
      self.Gamma_n1[p]        = zero
      self.Gamma_n[p]         = zero
      self.dissipation_n[p]   = zero
      self.dissipation_n1[p]  = zero
      self.old_active_size[p] = 0
      self.new_active_size[p] = 0
      self.is_melt[p]         = 0

      for slip in range(self.nslip):
        self.old_active_set[p, slip] = 0
        self.new_active_set[p, slip] = 0

      # update Schmid tensor
      rot_matrix = tt.euler2matrix(rotations[p,0], rotations[p,0], rotations[p,0])
      for slip in range(self.nslip):
        m_normal = self.slip_normal[slip]
        s_direct = self.slip_direct[slip]
        m_normal.normalized()
        s_direct.normalized()
        P_Schmid_tmp = s_direct.outer_product(m_normal)
        self.P_Schmid[p,slip] = rot_matrix @ P_Schmid_tmp @ rot_matrix.transpose()
        self.P_Schmid[p,slip + self.nslip] = -self.P_Schmid[p,slip]

###########################################################
#                                                         #
#          stress update for 2D plane strain              #
#                                                         #
###########################################################
  @ti.func
  def CP_Anand_update_2d(self, p, thread_id, F22, L22, dt):
    F33 = ti.Matrix.identity(float, 3)
    L33 = ti.Matrix.zero(float, 3, 3)
    for i, j in ti.static(ti.ndrange(2, 2)):
      F33[i, j] = F22[i, j]
      L33[i, j] = L22[i, j]
    stress33, pressure, temperature, is_melt, gamma, dissipation,heat_cap,T1,T2 \
      = self.CP_Anand_update_3d(p, thread_id, F33, L33, dt)
    stress = ti.Matrix.zero(float, 2, 2)
    for i, j in ti.static(ti.ndrange(2, 2)):
      stress[i, j] = stress33[i, j]
    return stress, pressure, temperature, is_melt, gamma, dissipation,heat_cap,T1,T2
  
###########################################################
#                                                         #
#          stress update for 3D problem                   #
#                                                         #
###########################################################
  @ti.func
  def CP_Anand_update_3d(self, p, thread_id, F33, L33, dt):
    zero = 0.0
    one  = 1.0
    two  = 2.0
    R10  = 10.0
    # initialization
    self.CP_svd.reset_thread(thread_id)
    F_n1 = F33
    self.T_n1[p] = self.T_n[p]
    Jdet = F_n1.determinant()
    self.new_active_size[p] = self.old_active_size[p]
    for slip in range(self.nslip):
      self.Gamma_n1[p]             = self.Gamma_n[p]
      self.new_active_set[p, slip] = self.old_active_set[p, slip]

    # step 1: trial state
    Fe_tr = F_n1 @ self.Fp_n[p].inverse()
    Ce_tr = Fe_tr.transpose() @ Fe_tr
    Ee_tr = 0.5 * (Ce_tr - ti.Matrix.identity(float, 3))

    # step 2:: calculate the trial stress
    self.Fp_n1[p] = self.Fp_n[p]
    PK2_tr, PK2_dev_tr, stiff_tr = self.elasticity.HMX_elasticity_IJSS_SE(p,Ee_tr)
    PK2 = PK2_tr
    PK2_dev = PK2_dev_tr
    sigma = tt.contravariant_push_forward(PK2_tr, Fe_tr) / Jdet
    pressure_tr = - sigma.trace() / 3.0

    # pressure-dependent melting point
    # Equation (19) in [Das et al., JAP, 2021]
    T_melt = self.Tm0 * pow(one + 0.5*(ti.abs(pressure_tr)+pressure_tr)/ self.Tma, self.Tmc)
    # thermal softening based on Johnson-Cook model
    soft_fraction = one - pow((self.T_n[p] - self.Tr) \
                  / (T_melt - self.Tr), self.CP_M)

    # step 3: calculate the trial resolved shear stress
    # step 4: Identify potentially active systems (F > 0)
    trial_active_size = 0
    for slip in range(self.nslip):
      tauy_n1, dtauy_n1 = self.CP_hardening(self.Gamma_n1[p], slip)
      trial_F = tt.contract33(self.P_Schmid[p,slip], PK2_dev_tr) \
              + soft_fraction * (self.CP_fp(pressure_tr, slip) - tauy_n1)
      if trial_F > zero: trial_active_size += 1
      trial_F = tt.contract33(self.P_Schmid[p,slip + self.nslip], PK2_dev_tr) \
              + soft_fraction * (self.CP_fp(pressure_tr, slip) - tauy_n1)
      if trial_F > zero: trial_active_size += 1

    if trial_active_size < 1:
      # elasticity
      self.new_active_size[p] = 0
      self.dissipation_n1[p] = self.dissipation_n[p]
    elif self.is_melt[p] or (soft_fraction < 0.1):
      # melting
      self.is_melt[p] = 1
      self.new_active_size[p] = 0
      # TODO: pressure and temperature dependent viscosity
      D33 = 0.5 * (L33 + L33.transpose())
      viscosity = 5.5e-6
      sigma_dev = 2.0 * viscosity * D33
      # total stress
      sigma = -pressure_tr * ti.Matrix.identity(float, 3) + sigma_dev
      self.dissipation_n1[p] = self.dissipation_n[p] \
                             + dt * tt.contract33(sigma, D33)
    else:
      # plasticity
      Gamma_min = zero
      update_I  = True
      update_II = True
      for S_iter in range(self.max_iter):
        # Check the size of J_active set
        n_active = self.new_active_size[p]
        update_I = (n_active >= 1)
        while update_I:
          n_active = self.new_active_size[p]
          if n_active == 0:
            update_II = True
            break
          # Initial values for plastic slip
          stiff = stiff_tr
          for ii in range(n_active):
            jj = self.new_active_set[p, ii]
            currslip = tt.slip_projection(jj, self.nslip)
            tauy_n, dtauy_n = self.CP_hardening(self.Gamma_n[p], currslip)
            self.CP_svd.Gamma[thread_id, ii] = zero
            self.CP_svd.residual[thread_id, ii] = tt.contract33(self.P_Schmid[p,jj], PK2_dev_tr) \
             + soft_fraction * (self.CP_fp(pressure_tr, currslip) - tauy_n)
          # Initial plastic deformation increment
          dFp = ti.Matrix.identity(float, 3)
          for ii in range(n_active):
            alpha = self.new_active_set[p, ii]
            dFp += self.CP_svd.Gamma[thread_id, ii] * self.P_Schmid[p,alpha]
          
          iiter = 0
          res0 = self.CP_Anand_norm_res(p, thread_id)
          while self.CP_Anand_norm_res(p, thread_id) / res0 > self.tol \
            and self.CP_Anand_norm_res(p, thread_id) > self.tol \
            and n_active > 0:
            # Jacobian matrix for local return mapping
            dFp_inv = dFp.inverse()
            for ii in range(n_active):
              for jj in range(n_active):
                # find the No. of slip system in active set
                alpha = self.new_active_set[p, ii]
                beta  = self.new_active_set[p, jj]
                currslip_1 = tt.slip_projection(alpha, self.nslip)
                currslip_2 = tt.slip_projection(beta, self.nslip)
                tauy_n1, dtauy_n1 = self.CP_hardening(self.Gamma_n1[p], currslip_1)
                d_dFp = -dFp_inv @ self.P_Schmid[p,beta] @ dFp_inv
                C_S_v = tt.contract42_3d(stiff, -d_dFp.transpose() @ Ce_tr @ dFp_inv)
                self.CP_svd.A[thread_id, ii, jj] \
                        = tt.contract33(self.P_Schmid[p,alpha], C_S_v) \
                        + soft_fraction * dtauy_n1
            # Inverse of Jacobian
            self.CP_svd.taichi_inverse(thread_id, p, n_active)
            for ii in range(n_active):
              self.CP_svd.Gamma[thread_id, ii] += self.CP_svd.d_Gamma[thread_id, ii]

            # update internal variables
            self.Gamma_n1[p] = self.Gamma_n[p]
            for ii in range(n_active):
              self.Gamma_n1[p] += self.CP_svd.Gamma[thread_id, ii]

            # update residual
            # step 6: compute plastic deformation gradient
            # step 7: normalize Fp
            dFp = ti.Matrix.identity(float, 3)
            for ii in range(n_active):
              alpha = self.new_active_set[p, ii]
              dFp += self.CP_svd.Gamma[thread_id, ii] * self.P_Schmid[p,alpha]
            self.Fp_n1[p] = dFp @ self.Fp_n[p]
            # FIXME: turn off this line to improve convergence
            self.Fp_n1[p] /= pow(self.Fp_n1[p].determinant(), one / 3.0)
            # step 8: compute Fe and stress
            Fe_n1 = F_n1 @ self.Fp_n1[p].inverse()
            Ee_n1 = 0.5 * (Fe_n1.transpose() @ Fe_n1 - ti.Matrix.identity(float, 3))
            PK2, PK2_dev, stiff = self.elasticity.HMX_elasticity_IJSS_SE(p,Ee_n1)
            # update residual for next NR iteration
            for ii in range(n_active):
              jj = self.new_active_set[p, ii]
              currslip = tt.slip_projection(jj, self.nslip)
              tauy_n1, dtauy_n1 = self.CP_hardening(self.Gamma_n1[p], currslip)
              # FIXME: dev[PK2] is used to compute shear stress
              #        This is difficult for anisotropic model
              self.CP_svd.residual[thread_id, ii] = tt.contract33(self.P_Schmid[p,jj], PK2_dev) \
               + soft_fraction * (self.CP_fp(pressure_tr, currslip) - tauy_n1)

            # FIXME: avoid infinite loop
            iiter += 1
            if iiter > 500:
              print("p: ", p)
              print("F: ", F33)
              print("L: ", L33)
              print("Fe_tr", Fe_tr)
              print("Fp_n: ", self.Fp_n[p])
              print("energy", self.energy_n[p])
              print("pressure: ", pressure_tr)
              print("T: ", self.T_n[p])
              print("Tm: ", T_melt)
              print("soft_fraction: ", soft_fraction)
              print("res0: ", res0)
              print("res: ", self.CP_Anand_norm_res(p, thread_id))
              print("n_active: ", n_active)
              self.fail_flag[None] += 1
              break

          # Update I: if Gamma_min < 0, drop it and reconstruct the active set
          n_active = self.new_active_size[p]
          drop_slip_system = 0
          Gamma_min = self.CP_svd.Gamma[thread_id, 0]
          for ii in range(n_active):
            if(Gamma_min > self.CP_svd.Gamma[thread_id, ii]):
              Gamma_min = self.CP_svd.Gamma[thread_id, ii]
              drop_slip_system = ii

          update_I = (Gamma_min < zero)
          if update_I:
            self.new_active_size[p] -= 1
            update_II  = False
            for ii in range(drop_slip_system, n_active - 1):
              self.new_active_set[p, ii] = self.new_active_set[p, ii+1]
          else:
            update_II  = True
            break

        # Update II
        if update_II and S_iter < (self.max_iter - 1):
          add_slip_system = 0
          F_max = zero
          # Find the slip systems not in the active set
          for i in range(2 * self.nslip):
            currslip = tt.slip_projection(i, self.nslip)
            tauy_n1, dtauy_n1 = self.CP_hardening(self.Gamma_n1[p], currslip)
            check_F = tt.contract33(self.P_Schmid[p,i], PK2_dev) \
                    + soft_fraction * (self.CP_fp(pressure_tr, currslip) \
                    - tauy_n1)
            for j in range(self.new_active_size[p]):
              if i == self.new_active_set[p, j]: check_F = zero
            if F_max < check_F:
              F_max = check_F
              add_slip_system = i

          # Check the maximum F
          if F_max > self.tol:
            slip = self.new_active_size[p]
            self.new_active_set[p, slip] = add_slip_system
            self.new_active_size[p] += 1
            # std::sort(active_set.begin(),active_set.end());
            update_I = True
          else:
            break
      # update Cauchy stress
      Fe_n1 = F_n1 @ self.Fp_n1[p].inverse()
      Ee_n1 = 0.5 * (Fe_n1.transpose() @ Fe_n1 - ti.Matrix.identity(float, 3))
      PK2, PK2_dev, stiff = self.elasticity.HMX_elasticity_IJSS_SE(p,Ee_n1)
      sigma = tt.contravariant_push_forward(PK2, Fe_n1) / Jdet

      # compute plastic dissipation
      dissipation = zero
      for ii in range(self.new_active_size[p]):
        alpha = self.new_active_set[p, ii]
        dissipation += tt.contract33(self.P_Schmid[p,alpha], PK2_dev) \
                     * self.CP_svd.Gamma[thread_id, ii]
      self.dissipation_n1[p] = self.dissipation_n[p] + dissipation
    # *************************************************************************
    #                      Uday's temperature evolution model                 *
    # *************************************************************************
    # FIXME: hard-code density because I am too tired!!!
    CP_rho0     = 1.9e-3
    CP_rho_inv  = Jdet / CP_rho0
    self.energy_n1[p] = self.energy_n[p] + dt * CP_rho_inv * tt.contract33(sigma, L33)
    # FIXME: Uday's model for temperature
    Uday_a  = 1.1
    Uday_b  = -0.2
    # *************************************************************************
    #                      START: cv options                                  *
    # *************************************************************************
    # constant cv
    # Uday_cv = 2.359e3
    # temperature dependent cv
    Uday_c0 = 5.265e-7
    Uday_c1 = 3.073e-4
    Uday_c2 = 1.831e-1
    Uday_c3 = 4.194e-4
    Uday_theta0 = one
    Uday_Jdet_inv = one / Jdet
    Uday_theta = Uday_theta0 * pow(Uday_Jdet_inv, Uday_a) * ti.exp(Uday_b * (Uday_Jdet_inv - one))
    Uday_TT1 = self.T_n[p] / Uday_theta
    Uday_TT2 = Uday_TT1 * Uday_TT1
    Uday_TT3 = Uday_TT1 * Uday_TT2
    Uday_cv = Uday_TT3 / (Uday_c0 + Uday_c1 * Uday_TT1 + Uday_c2 * Uday_TT2 + Uday_c3 * Uday_TT3)
    # *************************************************************************
    #                      END: cv options                                    *
    # *************************************************************************
    Uday_Gamma = Uday_a + Uday_b * Jdet
    # self.T_n1[p] = self.Tr * pow(Uday_Jdet_inv, Uday_Gamma) \
    #              + (self.energy_n1[p] - Uday_ec) / Uday_cv
    is_compress = two * ti.cast((Uday_Jdet_inv - one) > zero, float) - one
    self.T_n1[p] = self.Tr * ti.exp(3.0 * is_compress \
                 * (Uday_Jdet_inv - one) * (Uday_Jdet_inv - one)) \
                 + CP_rho_inv * self.dissipation_n1[p] / Uday_cv
    
    T1 = self.Tr * ti.exp(3.0 * is_compress * (Uday_Jdet_inv - one) * (Uday_Jdet_inv - one))
    T2 = CP_rho_inv * self.dissipation_n1[p] / Uday_cv


    return sigma, -sigma.trace() / 3.0, self.T_n1[p], \
           self.is_melt[p], self.Gamma_n1[p], self.dissipation_n1[p], Uday_cv,T1,T2

###########################################################
#                                                         #
#        Update internal variables from n to n+1          #
#                                                         #
###########################################################
  @ti.func
  def CP_Anand_save_state(self, p,fric_t):
    self.Fp_n[p] = self.Fp_n1[p]
    self.T_n[p]  = self.T_n1[p] + fric_t
    self.energy_n[p] = self.energy_n1[p]
    self.dissipation_n[p] = self.dissipation_n1[p]
    self.old_active_size[p] = self.new_active_size[p]
    self.Gamma_n[p] = self.Gamma_n1[p]
    for ii in range(self.nslip):
      self.old_active_set[p, ii] = self.new_active_set[p, ii]

###########################################################
#                                                         #
#        Compute the norm of the residual                 #
#                                                         #
###########################################################
  @ti.func
  def CP_Anand_norm_res(self, p, thread_id):
    n_active = self.new_active_size[p]
    norm_res = 0.0
    for ii in range(n_active):
      norm_res += self.CP_svd.residual[thread_id, ii] \
                * self.CP_svd.residual[thread_id, ii]
    norm_res = ti.sqrt(norm_res)
    return norm_res

###########################################################
#                                                         #
#        Pressure dependent yield stress                  #
#                                                         #
###########################################################
  @ti.func
  def CP_fp(self, pressure, slip):
    zero = 0.0
    two  = 2.0
    a1   = 0.001
    a2   = 1000.0
    p    = pressure
    p2   = p * p
    f_p  = -100.0
    if pressure <= zero:
      if slip == 0:
        f_p = - 0.0374962916033253*a2
      elif slip == 1:
        f_p = - 0.359494146630844*a2
      elif slip == 2:
        f_p = - 0.0984960593975702*a2
      elif slip == 3:
        f_p = - 0.122002229999663*a2
      elif slip == 4:
        f_p = - 0.0374962916033253*a2
      elif slip == 5:
        f_p = - 0.123818181818182*a2
    else:
      if slip == 0:
        f_p = -0.00200615997922430   *a1*p2 - 0.0375004753162732*p \
            - 0.0374962916033253*a2
      elif slip == 1:
        f_p = - 0.0738338937680423*p - 0.359494146630844*a2
      elif slip == 2:
        f_p = - 0.0376116451910227*p - 0.0984960593975702*a2
      elif slip == 3:
        f_p = -0.00296297098765181   *a1*p2 + 0.0220002929628914*p \
            - 0.122002229999663*a2
      elif slip == 4:
        f_p = -0.00200615997922430   *a1*p2 - 0.0375004753162732*p \
            - 0.0374962916033253*a2
      elif slip == 5:
        f_p = - 0.0430181818181818*p - 0.123818181818182*a2
    if f_p < -3.0e3: f_p = -3.0e3
    return f_p

###########################################################
#                                                         #
#        Pressure dependent yield stress                  #
#                                                         #
###########################################################
  @ti.func
  def CP_hardening(self, gamma, slip):
    one  = 1.0
    gf   = 0.0
    if   slip == 0: gf = 45.4
    elif slip == 1: gf = 19.0
    elif slip == 2: gf = 59.1
    elif slip == 3: gf = 46.2
    elif slip == 4: gf = 45.4
    elif slip == 5: gf = 67.1
    hard_tanh = ti.tanh(self.CP_hab * gamma / gf)
    gh = gf * hard_tanh
    dg = self.CP_hab * (one - hard_tanh * hard_tanh)
    return gh, dg

###########################################################
#                                                         #
#        Pressure dependent yield stress                  #
#                                                         #
###########################################################
  @ti.func
  def get_fail_flag(self):
    return self.fail_flag[None]

###########################################################
#                                                         #
#        Artificial viscosity for 2D problem              #
#                                                         #
###########################################################
  @staticmethod
  @ti.func
  def artificial_viscosity_2d(dx, rho0, F, L):
    # compute coefficients
    av_c0 = 0.1
    av_c1 = 1.0
    c_sound = 2.77e3
    av_0 = av_c0 * dx * dx * rho0
    av_1 = av_c1 * dx * c_sound * rho0
    # update artificial viscosity
    Jdet = F.determinant()
    dJdet = Jdet * (F.inverse() @ L @ F).trace()
    dJ_J = dJdet / Jdet
    return av_0 * dJ_J * abs(dJ_J) + av_1 * dJ_J

###########################################################
#                                                         #
#        Isotropic Kirchhoff model                        #
#          No longer used                                 #
#                                                         #
###########################################################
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
    return Se, Se, Ce

@ti.func
def eig33(A):
  U, sig, V = ti.svd(A)
  for d in ti.static(range(2)):
    eig = (U[0, d] + V[0, d]) * (U[0, d] + V[0, d]) \
        + (U[1, d] + V[1, d]) * (U[1, d] + V[1, d]) 
    if eig <= 1.0e-5:
      sig[d, d] = -sig[d, d]
  return sig, U