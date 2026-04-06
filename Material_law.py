import taichi as ti
import numpy as np 

#############################
# units : mm, N, MPa, g, K, ms 
#############################

@ti.data_oriented
class Neo_hookean_hyperelastic:
    def __init__(self,E,n):
        self.E = E # Young Modulus
        self.n = n # poisson ratio
        self.lamda = (E * n) /( (1+n)*(1-2*n))
        self.mu = E / ( 2 * (1+n))

    @ti.func
    def CP_Anand_init(self):
        pass

    @ti.func
    def stress_strain(self,F):
        J = F.determinant()
        Ft = F.transpose()
        C = Ft @ F
        e = 1/2 * (C - ti.Matrix.identity(float,2))
        Finv_T = Ft.inverse()
        P = self.mu * (F - Finv_T) + self.lamda * ti.math.log(J) * Finv_T
        s = 1/J * (P @ F.transpose())
        return s,e
    
    @ti.func
    def Rankine_damage(self,stress,old_d,lc):
        s_max = 300
        E = 21000
        Gf = 0.1 
        val,_ = eig33(stress)
        s_1 = val[0,0]
        s_2 = val[1,1]
        sigma_e = ti.max(s_1,s_2)
        new_particle_damage = old_d
        if sigma_e>s_max :
            H_bar_s = s_max ** 2.0 / (2.0 * E * Gf)
            H_s = H_bar_s * lc / (1 - H_bar_s)
            particle_damage = (1 + H_s) * (1.0 - s_max / sigma_e)
            new_particle_damage = ti.min(ti.max(old_d,particle_damage),1.0)
        return new_particle_damage

@ti.data_oriented
class Cohesive_law:
    def __init__(self,n_elements,t_max,fail_sep,crit_fraction):
        self.t_max = t_max
        self.fail_sep = fail_sep
        self.crit_sep = crit_fraction*self.fail_sep
    
        self.beta = 1.0
        self.T_ref = 298.0 

        self.max_sep = ti.field(float,shape=n_elements)
        self.max_sep.fill(self.crit_sep) 
        self.damage = ti.field(float,shape=n_elements)
        self.temperature =  ti.field(float,shape=n_elements)
        
        self.disp_jump = ti.Vector.field(2, dtype=float, shape=n_elements)
        self.traction_force = ti.Vector.field(2, dtype=float, shape=n_elements)
        self.effective_traction = ti.field(dtype=float,shape=n_elements)

        self.normal = ti.Vector.field(2, dtype=float, shape=n_elements)
        self.tangent = ti.Vector.field(2, dtype=float, shape=n_elements)
    
    def reset(self):
        self.max_sep.fill(self.crit_sep) 
        self.damage.fill(0.0)

    @ti.func
    def get_traction(self,sep_n,sep_t,temp,p):
        eff_sep = ti.sqrt(self.beta**2*sep_t**2 + sep_n**2)
        #eff_sep = sep_n
        eff_trac = 0.0
        self.max_sep[p] = ti.max(eff_sep,self.max_sep[p])
        self.temperature[p] = temp
        n = eff_sep/self.max_sep[p]
        sep_bar = self.max_sep[p]
        if sep_bar <= self.crit_sep:
            eff_trac = self.t_max/self.crit_sep * sep_bar
        else:
            eff_trac = ti.max(self.t_max - self.t_max/(self.fail_sep-self.crit_sep) * (sep_bar-self.crit_sep),0.0)
        eff_trac *= n
        temp_diff = 1/2*(ti.abs(temp-self.T_ref)+temp-self.T_ref)
        eff_trac *= ti.exp(-temp_diff/self.T_ref)
        #Update damage
        diff = eff_sep - self.crit_sep
        diff_bar = 0.5 * (abs(diff) + diff)
        damage = ti.math.sign(diff_bar)
        #damage = 1 - (1 - diff_bar/(self.fail_sep-self.crit_sep))**6.0
        self.damage[p] = ti.min(ti.max(damage,self.damage[p]),1.0)
        return eff_trac,eff_sep

@ti.data_oriented
class Binder:
    def __init__(self,T0,cv,N_prony,lamda,p_rho,K0,binder_particles,p_vol,dt):
        
        self.dt = dt
        self.n_particles_binder = binder_particles
        self.N_prony = N_prony

        self.T0 = T0         #Initial temperature
        self.cv = cv         #Specific heat [N*mm/(g*K)]
        self.lam = lamda     #Bulk modulus
        self.rho = p_rho     #Density
        self.V0 = 1.0/p_rho

        if N_prony==0: 
            self.G_0 = 1.677 #MPa
            self.update_func = self.stress_update_simple
            print('simple')
        else: 
            self.update_func = self.stress_update
            # G_i = np.array([4.55E+01, 5.01E+01, 5.52E+01, 5.95E+01, 7.56E+01, 
            #                 8.45E+01, 9.62E+01, 1.13E+02,1.26E+02, 1.70E+02, 
            #                 2.05E+02, 2.49E+02, 2.99E+02, 3.62E+02, 3.82E+02,
            #                 3.87E+02, 3.21E+02])[:self.N_prony]
            #Ref : Viscoelastic model from PBX binders (PBX 9501)
            G_i = np.array([0.0042,0.0074,0.0158,0.038,0.0676,     
                            0.0891,0.1156,0.1422,0.1622,0.2218,
                            0.4753,2.6181,12.883,52.481,223.87,
                            436.32,457.09,346.74,251.19,177.83,
                            117.49,75.858])[:self.N_prony]
            #Relaxation times
            relax_times = 1.5 * np.array([10**(6-i) for i in range(G_i.shape[0])]) * 1000.0 # in ms
            self.G_0 = np.sum(G_i) #Normalized shear modulus
            self.G_inf = 0.0
            self.gamma = ti.field(dtype = ti.float64,shape = N_prony)
            self.relax_ti = ti.field(dtype = ti.float64,shape = N_prony)
            self.gamma.from_numpy(G_i/self.G_0)
            self.relax_ti.from_numpy(relax_times)
            self.N_Sn = ti.Matrix.field(3,3,dtype=ti.float64,shape=self.n_particles_binder)                 #P-K stress
            self.N_Hn  = ti.Matrix.field(3,3,dtype=ti.float64,shape=(self.n_particles_binder,N_prony))      #Internal variable
            #Temperature parameters of viscoelastic material
            self.NC_C1     = 6.5    #Ref : Viscoelastic model from PBX binders
            self.NC_C2     = 120.0  #Ref : Viscoelastic model from PBX binders
        
        #Internal variables 
        self.Tn  = ti.field(dtype=ti.float64,shape=self.n_particles_binder)                             #Temperature
        self.energy  = ti.field(dtype=ti.float64,shape=self.n_particles_binder)                         #Specific internal energy
        self.CCE  = ti.field(dtype=ti.float64,shape=self.n_particles_binder)                        
        self.Tn.fill(self.T0)
        #EOS 
        self.a   = 1.1  #Not used
        self.b   = -0.2 #Not used
        self.K0  = K0
        self.K0p = 5.8
        #self.K0 = 3.75e3 #MPa
        #self.K0  = 3.65e3       #Mpa (PBX 9501)

    def reset(self):
        self.Tn.fill(0.0)
        self.energy.fill(0.0)
        self.CCE.fill(0.0)
        self.N_Hn.fill(0.0)
        self.N_Sn.fill(0.0)
        
    @ti.func
    def Neo_Hookean_Simo(self,JxX, F_bar):
        # update volumetric part
        # U(J) = 1/2 * (1/2 * (J^2 - 1) - ln(J))
        theta1 = 0.5 * (JxX * JxX - 1.0) / JxX
        pressure = self.lam * theta1 * JxX * ti.Matrix.identity(float, 3)
        # update deviatoric part
        # W(F) = mu * (b - I2)
        # output: tau = J * sigma = Kirchhoff stress
        b_bar = F_bar @ F_bar.transpose()
        b_dev = b_bar - (1.0 / 3.0) * b_bar.trace() * ti.Matrix.identity(float, 3)
        tau_dev = self.G_0 * b_dev
        return pressure, tau_dev
    
    @ti.func
    def EOS_update(self, Jdet):
        k_a  = 3/2 * self.K0
        k_b  = 3/4 * (self.K0p - 4)
        # isothermal part of EOS
        sigma_eos = k_a * (pow(Jdet, -7/3) - pow(Jdet, - 5/3)) \
                * (1 + k_b * (pow(Jdet, -2/3) - 1))
        # Cold compression energy 
        pc_int = self.V0 * (k_a * (1.0 - k_b) \
                * (1.5 * pow(1/Jdet, 2.0 / 3.0) - 0.75 * pow(1/Jdet, 4.0 / 3.0)) \
                + k_a * k_b * (0.75 * pow(1/Jdet, 4.0 / 3.0) - 0.5 * pow(1/Jdet, 2.0))) \
                - self.V0 * (0.75 * k_a - 0.5 * k_a * k_b)
        ec = - pc_int
        return -sigma_eos,ec
    
    #Not in use
    # @ti.func
    # def EOS_new(self,Jdet,energy):
    #     #EOS for binder (from Uday) 
    #     V = Jdet * self.V0
    #     new_rho = (self.rho * self.V0)/V
    #     gamma = 1 * self.rho/new_rho
    #     theta = 1 - self.rho/new_rho
    #     sigma_eos = gamma * energy/V
    #     if V<=self.V0: 
    #         sigma_eos += self.K0*theta/(1-2.2*theta)**2 *(1- gamma/(2*V)*(V-self.V0))
    #     elif V>self.V0: 
    #         sigma_eos += self.K0*(self.V0/V-1)
    #     return -sigma_eos
    
    # #Not in use
    # @ti.func
    # def EOS_update1(self, F, energy):
    #     #EOS with energy term
    #     Jdet = F.determinant()
    #     k_a = 1.5 * self.K0
    #     k_b = 0.75 * (self.K0p - 4.0)
    #     Vn1 = Jdet * self.V0
    #     Gamma = self.a + self.b * Jdet
    #     pc = k_a * (pow(Jdet, -7.0 / 3.0) - pow(Jdet, -5.0 / 3.0)) \
    #     * (1.0 + k_b * (pow(Jdet, -2.0 / 3.0) - 1.0))
        
    #     pc_int = self.V0 * (k_a * (1.0 - k_b) \
    #         * (1.5 * pow(1/Jdet, 2.0 / 3.0) - 0.75 * pow(1/Jdet, 4.0 / 3.0)) \
    #         + k_a * k_b * (0.75 * pow(1/Jdet, 4.0 / 3.0) - 0.5 * pow(1/Jdet, 2.0))) \
    #         - self.V0 * (0.75 * k_a - 0.5 * k_a * k_b)
    #     ec = - pc_int
    #     pn1 = pc + (Gamma / Vn1) * (energy - ec)
    #     return -pn1

    @ti.func
    def stress_update(self,F,p,L):
        F33 = ti.Matrix.identity(ti.f64, 3)
        for i, j in ti.static(ti.ndrange(2, 2)):
            F33[i, j] = F[i, j]
        J_det = F33.determinant()
        F_bar = F33 / pow(J_det, 1.0 / 3.0)
        F_bar_inv = F_bar.inverse()
        #Update stress
        _,tau_dev = self.Neo_Hookean_Simo(J_det,F_bar)
        sigma_BM,CCE = self.EOS_update(J_det)
        #print(CCE-CCE1)
        # #sigma_BM = self.EOS_new(J_det,self.energy[p])
        Sn1_33 = F_bar_inv @ tau_dev @ F_bar_inv.transpose()
        Sn1_33 = 1/2 * (Sn1_33 + Sn1_33.transpose())
        gg = self.G_inf
        sum_Hnt = ti.Matrix.zero(dt=ti.f64,n=3,m=3)
        for i in range(self.N_prony):
            a_T = ti.exp(-self.NC_C1*(self.Tn[p] - self.T0)/(self.NC_C2 + self.Tn[p] - self.T0))   #shift factor, Ref : Viscoelastic model from PBX binder
            dt_relax = self.dt / (a_T * self.relax_ti[i])
            exp_dt = ti.exp(-1/2 * dt_relax)   
            Hnt = ti.exp(-dt_relax) * self.N_Hn[p, i] - exp_dt * self.N_Sn[p]
            gg += exp_dt * self.gamma[i]
            sum_Hnt += self.gamma[i] * Hnt
            N_Hn1 = Hnt + exp_dt * Sn1_33
            #Update internal variable
            self.N_Hn[p, i] = N_Hn1

        hn_bar = F_bar @ sum_Hnt @ F_bar.transpose()
        dev_hn_bar = hn_bar - (1.0 / 3.0) * hn_bar.trace() * ti.Matrix.identity(ti.f64, 3)
        #tau = J_det*sigma_BM * ti.Matrix.identity(ti.f64, 3) + tau_dev 
        tau = J_det*sigma_BM * ti.Matrix.identity(ti.f64, 3) +  gg*tau_dev + dev_hn_bar
        # Update state variables
        self.N_Sn[p] = Sn1_33
        S22 = ti.Matrix.zero(ti.f64, 2, 2)
        S33 = tau/J_det
        new_energy = 0.0
        # Internal energy 
        for i, j in ti.static(ti.ndrange(2, 2)):
            new_energy += self.dt * (gg*tau_dev + dev_hn_bar)[i, j] * L[i, j] / self.rho
            S22[i, j] = S33[i, j]
        self.energy[p] += new_energy
        self.CCE[p] = CCE
        self.Tn[p] = self.T0 + (self.energy[p])/self.cv
        return S22,self.Tn[p]
    
    @ti.func
    def stress_update_simple(self,F,p,L):
        F33 = ti.Matrix.identity(ti.f64, 3)
        for i, j in ti.static(ti.ndrange(2, 2)):
            F33[i, j] = F[i, j]
        J_det = F33.determinant()
        F_bar = F33 / pow(J_det, 1.0 / 3.0)
        #Update stress
        _,tau_dev = self.Neo_Hookean_Simo(J_det,F_bar)
        sigma_BM,CCE,_ = self.EOS_update(J_det)
        tau = J_det*sigma_BM * ti.Matrix.identity(ti.f64, 3) + tau_dev 
        S22 = ti.Matrix.zero(ti.f64, 2, 2)
        S33 = tau/J_det
        new_energy = 0.0
        # Internal energy 
        for i, j in ti.static(ti.ndrange(2, 2)):
            new_energy += self.dt * tau[i, j] * L[i, j] / self.rho
            S22[i, j] = S33[i, j]
        self.energy[p] += new_energy
        self.CCE[p] = CCE
        self.Tn[p] = self.T0 + (self.energy[p]-CCE)/self.cv
        return S22,self.Tn[p]

@ti.func
def eig33(A):
  U, sig, V = ti.svd(A)
  for d in ti.static(range(2)):
    eig = (U[0, d] + V[0, d]) * (U[0, d] + V[0, d]) \
        + (U[1, d] + V[1, d]) * (U[1, d] + V[1, d]) 
    if eig <= 1.0e-5:
      sig[d, d] = -sig[d, d]
  return sig, U
#------------------------------------------------------------------------------------


@ti.func
def test_stress(F):
    F33 = ti.Matrix.identity(ti.f64, 3)
    for i, j in ti.static(ti.ndrange(2, 2)):
        F33[i, j] = F[i, j]
    
    J_det = F33.determinant()
    F_bar = F33 / pow(J_det, 1.0 / 3.0)

    theta1 = 0.5 * (J_det * J_det - 1.0) / J_det
    pressure = 5000.0 * theta1 * J_det * ti.Matrix.identity(float, 3)

    b_bar = F_bar @ F_bar.transpose()
    b_dev = b_bar - (1.0 / 3.0) * b_bar.trace() * ti.Matrix.identity(float, 3)
    tau_dev = 5000.0*b_dev
    
    S33 = tau_dev/J_det + pressure
    ST = ti.Matrix.zero(ti.f64, 2, 2)
    for i, j in ti.static(ti.ndrange(2, 2)):
        ST[i, j] = S33[i, j]
    return ST,298.0,1000.0





# @ti.func
# def J2RadialReturn(p):
#   sqr23 = ti.sqrt(2.0/3.0)
#   R2G   = 2.0 * mu_0
#   R23   = 2.0 / 3.0
#   # approximate strain rate required by JC model
#   D = 0.5 * (L[p] + L[p].transpose())
#   D_dev = D - (D.trace() / 2.0) * ti.Matrix.identity(float, 2)
#   D_norm = 0.0
#   for i, j in ti.static(ti.ndrange(2, 2)):
#     D_norm += D_dev[i, j] * D_dev[i, j]
#   e_dot  = 1.0 + C_rate * ti.log(max(1.0, ti.sqrt(D_norm)))
#   # logrithmic strain
#   dF = ti.Matrix.identity(float, 2) + dt * L[p]
#   # convection in substep()
# # F[p] = dF @ F[p]
#   # stress update algorithm in 3D
#   dF33 = ti.Matrix.identity(float, 3)
#   for i, j in ti.static(ti.ndrange(2, 2)):
#     dF33[i, j] = dF[i, j]
#   U, sig, V = ti.svd(2.0 * epse_n[p])
#   for d in ti.static(range(3)):
#     eig = (U[0,d]+V[0,d])*(U[0,d]+V[0,d]) + (U[1,d]+V[1,d])*(U[1,d]+V[1,d]) + (U[2,d]+V[2,d])*(U[2,d]+V[2,d])
#     if eig <= J2_tol:
#       sig[d,d] = -sig[d,d]
#   for d in ti.static(range(3)):
#     sig[d, d] = ti.exp(sig[d, d])
#   Be_n = U @ sig @ U.transpose()
#   Be_n1_tr = dF33 @ Be_n @ dF33.transpose()
#   U, sig, V = ti.svd(Be_n1_tr)
#   for d in ti.static(range(3)):
#     eig = (U[0,d]+V[0,d])*(U[0,d]+V[0,d]) + (U[1,d]+V[1,d])*(U[1,d]+V[1,d]) + (U[2,d]+V[2,d])*(U[2,d]+V[2,d])
#     if eig <= J2_tol:
#       sig[d,d] = -sig[d,d]
#   for d in ti.static(range(3)):
#     sig[d, d] = 0.5 * ti.log(sig[d, d])
#   epse_n1_tr = U @ sig @ U.transpose()
#   a_n        = a_p[p]
#   # JC_update: extract temperature
#   T_n        = T_p[p]
#   # artificial viscosity
#   q_av = 0.0
# # deev_dt = L[p].trace()
# # if deev_dt < 0:
# #   rhot = p_rho * F[p].determinant()
# #   q_av = av0 * rhot * l2_av * deev_dt * deev_dt \
# #        - av1 * rhot * l_av  * c_sound * deev_dt
#   # Return Mapping Algorithm
#   eev = epse_n1_tr.trace()
#   e_n1 = epse_n1_tr - (eev / 3.0) * ti.Matrix.identity(float, 3)
#   str_n1 = R2G * e_n1
#   normstr = 0.0
#   for i, j in ti.static(ti.ndrange(3, 3)):
#     normstr += str_n1[i, j] * str_n1[i, j]
#   normstr = ti.sqrt(normstr)
#   # JC_update: Johnson Cook yield stress
#   ftr_n1 = normstr - sqr23 * e_dot * (sigy + K_0 * (a_n ** nn) ) * (1.0 - (T_n - Tr) * TmTr)
#   a_n1 = 0.0
#   ee_n1 = ti.Matrix.zero(float, 3, 3)
#   s_n1 = ti.Matrix.zero(float, 3, 3)
#   if ftr_n1 <= J2_tol:
#       s_n1 = str_n1
#       ee_n1 = epse_n1_tr
#       a_n1 = a_n
#       # JC_update: temperature update
#   elif T_n > Tm - 1.0:
#       s_n1  = ti.Matrix.zero(float, 3, 3)
#       dgama = normstr / R2G
#       n_n1  = str_n1 / normstr
#       ee_n1 = epse_n1_tr - dgama * n_n1
#       a_n1  = a_n
#   else:
#       # JC_update: return mapping algorithm
#       dgama = 0.0
#       a_n1  = a_n
#       n_n1  = str_n1 / normstr
#       sigf  = sqr23 * e_dot * (sigy + K_0 * (a_n1 ** nn))
# #     *************************************************
# #     *            explicit Johnson-Cook              *
# #     *************************************************
#       while abs(ftr_n1) > J2_tol:
#           dfdr = R2G + R23 * K_0 * nn * (a_n1 ** (nn - 1.0)) * (1.0 - (T_n - Tr) * TmTr)
#           dgama = dgama + ftr_n1 / dfdr
#           a_n1 = a_n + sqr23 * dgama
#           sigf = sqr23 * e_dot * (sigy + K_0 * (a_n1 ** nn))
#           s_n1 = str_n1 - R2G * dgama * n_n1
#           normsn1 = 0.0
#           for i, j in ti.static(ti.ndrange(3, 3)):
#             normsn1 += s_n1[i, j] * s_n1[i, j]
#           normsn1 = ti.sqrt(normsn1)
#           ftr_n1 = normsn1 - sigf * (1.0 - (T_n - Tr) * TmTr)
#       ee_n1 = epse_n1_tr - dgama * n_n1
# #
# # *************************************************
# # *   update energy, temperature, and pressure    *
# # *************************************************
# #
#   press = Tillotson_EOS(p, s_n1)
# #
# # *************************************************
# # *          update internal variable             *
# # *************************************************
# #
#   a_p[p]    = a_n1
#   epse_n[p] = ee_n1
#   stress33 = s_n1 - (press + q_av) * ti.Matrix.identity(float, 3)
#   stress = ti.Matrix.zero(float, 2, 2)
#   for i, j in ti.static(ti.ndrange(2, 2)):
#     stress[i, j] = stress33[i, j]
#   return stress
# #
# # *************************************************
# # *                                               *
# # *   Update energy, temperature, and pressure    *
# # *   with Tillotson Equation of State            *
# # *   Output:                                     *
# # *     pressure, T_p[p], e_p[p]                  *
# # *     positive for compression                  *
# # *                                               *
# # *************************************************
# #
# @ti.func
# def Tillotson_EOS(p, s_n1):
# # material parameters
#   aa_eos = 0.85
#   A_eos = 5.9e3
#   B_eos = 1.9e4
#   cv = 1.466e9
# # state variables
#   Jinv = 1.0 / F[p].determinant()
#   rho_t = p_rho * Jinv
#   mu_compress = Jinv - 1.0
# # volumetric deviatoric split
#   deps = dt * L[p]
#   dev = deps.trace()
# # prediction of internal energy
#   s_d = 0.0
#   for i, j in ti.static(ti.ndrange(2, 2)):
#     s_d += s_n1[i, j] * deps[i, j]
#   e_p[p] += s_d / rho_t
# # prediction of pressure (positive for compression)
#   press = aa_eos * rho_t * e_p[p] + A_eos * mu_compress
#   if mu_compress > 0.0:
#     press += B_eos * mu_compress * mu_compress
# # correction of internal energy
#   e_p[p] -= press * dev / rho_t
# # correction of pressure (positive for compression)
#   press = aa_eos * rho_t * e_p[p] + A_eos * mu_compress
#   if mu_compress > 0.0:
#     press += B_eos * mu_compress * mu_compress
# # update temperature
#   T_p[p] = Tr + e_p[p] / cv
#   return press
