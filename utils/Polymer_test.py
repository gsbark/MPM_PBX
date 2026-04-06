#
# Ran Ma
# 08/09/2021

import taichi as ti
import matplotlib.pyplot as plt 
import numpy as np 


ti.init(arch=ti.cuda, default_ip=ti.i32, default_fp=ti.f64, fast_math=False)


@ti.data_oriented
class BM_EOS:
  def __init__(self):
    self.cv  = 1.100e9 # (N * mm)/(g * K)
    self.C0  = 0.1
    self.C1  = 1.0
    self.rho = 1.037e-3 #g/mm3
    self.K0  = 3.75e3 #MPa
    self.c   = (3.75e3/1.003e-3)**0.5 # mm/ms
    self.K0p = 5.8

  @ti.func
  def EOS_update(self, F):
    Jdet = F.determinant()
    R32 =  3.0 / 2.0
    R73 =  7.0 / 3.0
    R53 =  5.0 / 3.0
    R23  = 2.0 / 3.0
    R34  = 3.0 / 4.0
    one = 1.0
    four = 4.0
    k_a  = R32 * self.K0
    k_b  = R34 * (self.K0p - four)

    # isothermal part of EOS
    sigma_eos = k_a * (pow(Jdet, -R73) - pow(Jdet, - R53)) \
              * (one + k_b * (pow(Jdet, -R23) - one))
    return -1*sigma_eos

  #Artificial viscosity for 2D problem
  #@staticmethod
  @ti.func
  def artificial_viscosity_2d(self,dx, rho0, F, L):
    # compute coefficients
    av_0 = self.C0 * dx * dx * rho0
    av_1 = self.C1 * dx * self.c * rho0
    # update artificial viscosity
    Jdet = F.determinant()
    dJdet = Jdet * (F.inverse() @ L @ F).trace()
    dJ_J = dJdet / Jdet
    sigma_av = av_0 * dJ_J * abs(dJ_J) + av_1 * dJ_J
    return sigma_av


# spatial discretization
dt = 1e-4
n_particles = 1

# Material parameters of polymer
NC_prony  = 20


NC_lam    = 4.0e3
NC_rho0   = 1.65e-9
NC_cp     = 2.35e9
NC_T0     = 273.0
NC_C1     = 165.0
NC_C2     = 960.0
NC_mu     = ti.field(dtype=float, shape=())
NC_rm_inf = ti.field(dtype=float, shape=())
NC_rm     = ti.field(dtype=float, shape=NC_prony)
NC_relax  = ti.field(dtype=float, shape=NC_prony)

# internal variables of polymer
NC_sn  = ti.Vector.field(6, dtype=float, shape=n_particles)
NC_hn  = ti.Vector.field(6, dtype=float, shape=(n_particles, NC_prony))
NC_hn1 = ti.Vector.field(6, dtype=float, shape=NC_prony)
NC_Tn  = ti.field(dtype=float, shape=n_particles)

# kinematics
F      = ti.Matrix.field(3, 3, dtype=float, shape=n_particles)
L      = ti.Matrix.field(3, 3, dtype=float, shape=n_particles)
out = ti.field(dtype=float, shape=n_particles)


G_i_np = np.array([0.0042,0.0074,0.0158,0.038,0.0676,  
                0.0891,0.1156,0.1422,0.1622,0.2218,
                0.4753,2.6181,12.883,52.481,223.87,
                436.32,457.09,346.74,251.19,177.83,
                117.49,75.858])[:NC_prony]

G_i = ti.field(dtype=float, shape=NC_prony)
G_i.from_numpy(G_i_np)

relax_times = 1.5 * np.array([10**(7-i) for i in range(G_i_np.shape[0])])
NC_relax.from_numpy(relax_times)

@ti.func
def Viscoelasticity_Simo(p,time):
# Box 10.1, Computational Inelasticity, Simo and Hughes
# Voigt notation: 11, 22, 33, 12, 23, 13
  half = 0.5
# Step 2: Update configurations
  JxX = F[p].determinant()
  F_bar = F[p] / pow(JxX, 1.0 / 3.0)
  F_bar_inv = F_bar.inverse()
# Step 3: Initial elastic Kirchhoff stress
  sigmap, tau_dev = Neo_Hookean_Simo(JxX, F_bar)
# Step 4: Update algorithmic internal variables
  sn1_33 = F_bar_inv @ tau_dev @ F_bar_inv.transpose()
  sn1 = ti.Vector.zero(float, 6)
  sn1[0] = sn1_33[0, 0]
  sn1[1] = sn1_33[1, 1]
  sn1[2] = sn1_33[2, 2]
  sn1[3] = half * (sn1_33[0, 1] + sn1_33[1, 0])
  sn1[4] = half * (sn1_33[1, 2] + sn1_33[2, 1])
  sn1[5] = half * (sn1_33[0, 2] + sn1_33[2, 0])
  gg = NC_rm_inf[None]
  gg1 = NC_rm_inf[None]
  sum_hnt = ti.Vector.zero(float, 6)
  for i in ti.static(range(NC_prony)):
    a_T = ti.exp(-NC_C1 * (NC_Tn[p] - NC_T0) / (NC_C2 + NC_Tn[p] - NC_T0))
    a_T = 1.0
    dt_relax = dt / (a_T * NC_relax[i])
    exp_dt = ti.exp(-half * dt_relax)
    hnt = ti.exp(-dt_relax) * NC_hn[p, i] - exp_dt * NC_sn[p]
    NC_hn1[i] = hnt + exp_dt * sn1
    gg += exp_dt * NC_rm[i]
    sum_hnt += NC_rm[i] * hnt
    gg1 += G_i[i]*ti.exp(-time/(a_T * NC_relax[i]))
    #print(time,ti.exp(-time/(a_T * NC_relax[i])))

# Step 5: Update algorithmic internal variables
  sum_hnt_33 = ti.Matrix.zero(float, 3, 3)
  sum_hnt_33[0, 0] = sum_hnt[0]
  sum_hnt_33[0, 1] = sum_hnt[3]
  sum_hnt_33[0, 2] = sum_hnt[5]
  sum_hnt_33[1, 0] = sum_hnt[3]
  sum_hnt_33[1, 1] = sum_hnt[1]
  sum_hnt_33[1, 2] = sum_hnt[4]
  sum_hnt_33[2, 0] = sum_hnt[5]
  sum_hnt_33[2, 1] = sum_hnt[4]
  sum_hnt_33[2, 2] = sum_hnt[2]
  hn_bar = F_bar @ sum_hnt_33 @ F_bar.transpose()
  dev_hn_bar = hn_bar - (1.0 / 3.0) * hn_bar.trace() * ti.Matrix.identity(float, 3)
  tau =  gg * tau_dev 
  #+ dev_hn_bar

  b_bar = F_bar @ F_bar.transpose()
  b_dev = b_bar - (1.0 / 3.0) * b_bar.trace() * ti.Matrix.identity(float, 3)
  tau_dev1 = gg1 * b_dev
  #print(gg1)

# Update state variables
  NC_sn[p] = sn1
  for i in ti.static(range(NC_prony)):
    NC_hn[p, i] = NC_hn1[i]
# Update temperature
  s_d = 0.0
  for i, j in ti.static(ti.ndrange(3, 3)):
    s_d += tau[i, j] * L[p][i, j]
  NC_Tn[p] += (dt / (NC_rho0 * NC_cp)) * s_d
  return tau/JxX

@ti.func
def Neo_Hookean_Simo(JxX, F_bar):
  # update volumetric part
  # U(J) = 1/2 * (1/2 * (J^2 - 1) - ln(J))
  theta1 = 0.5 * (JxX * JxX - 1.0) / JxX
  sigmap = NC_lam * theta1 * JxX * ti.Matrix.identity(float, 3)
  # update deviatoric part
  # W(F) = mu * (b - I2)
  # output: tau = J * sigma = Kirchhoff stress
  b_bar = F_bar @ F_bar.transpose()
  b_dev = b_bar - (1.0 / 3.0) * b_bar.trace() * ti.Matrix.identity(float, 3)
  tau_dev = NC_mu[None] * b_dev
  return sigmap, tau_dev

@ti.kernel
def reset():
  zero     = 0.0
  NC_mu[None] = zero
  
  for i in ti.static(range(NC_prony)):
    NC_mu[None] += G_i[i]
  for i in ti.static(range(NC_prony)):
    NC_rm[i] = G_i[i] / NC_mu[None]
  NC_rm_inf[None] = 0.0
  for i in NC_sn:
    NC_sn[i]  = ti.Vector.zero(float, 6)
  for i, j in NC_hn:
    NC_hn[i, j]  = ti.Vector.zero(float, 6)
  L_temp = ti.Matrix.zero(float, 3, 3)
  L_temp[0, 0] = 0.1
  for i in F:
    F[i]     = ti.Matrix.identity(float, 3)
    L[i]     = L_temp
    NC_Tn[i] = NC_T0


def test(dt,nstep):

  @ti.kernel
  def substep(time:float):
    for p in F:
      F[p] += dt * (L[p] @ F[p])
      stress = Viscoelasticity_Simo(p,time)
      print(stress[0,0])
      out[p] = stress[0,0]
    
  reset()
  pl = []
  time = 0.0
  for ii in range(nstep):
    time +=dt
    substep(time)
    pl.append(out.to_numpy())
#   plt.plot(np.arange(nstep),pl)
  return pl
pl = test(1e-4,100)
plt.plot(np.linspace(0,1e-3,100),pl)
pl = test(1e-3,10)
plt.plot(np.linspace(0,1e-3,10),pl)
plt.show()
