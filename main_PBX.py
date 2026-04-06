import taichi as ti
import numpy as np
import os
import shutil
from Material_law import Cohesive_law,Binder,test_stress
from utils import CP_Anand_HMX
from Preprocess import Preprocess_MPM
from time import perf_counter
       
@ti.kernel
def reset_CMZ(MPM:ti.template()):   
    #Reset step
    for i, j in MPM.grid_m_hmx:
        
        #Kinematic vars
        MPM.grid_m_hmx[i, j] = 0.0
        MPM.grid_m_binder[i, j] = 0.0

        MPM.grid_mv_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_mv_binder[i, j] = ti.Vector.zero(ti.f64, 2)

        MPM.grid_v_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_v_binder[i, j] = ti.Vector.zero(ti.f64, 2)
        
        #Forces 
        MPM.grid_F_int_hmx[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_F_int_binder[i,j] = ti.Vector.zero(ti.f64, 2)
       
        MPM.grid_hmx_CMZ_normal[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_hmx_CMZ_tangential[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_hmx_CMZ[i,j] = ti.Vector.zero(ti.f64, 2)

        MPM.grid_binder_CMZ_normal[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_binder_CMZ_tangential[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_binder_CMZ[i,j] = ti.Vector.zero(ti.f64, 2)
        
        #Normals
        MPM.grid_n_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_n_binder[i, j] = ti.Vector.zero(ti.f64, 2)

        MPM.grid_n_hmx_dw[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_n_binder_dw[i, j] = ti.Vector.zero(ti.f64, 2)

        #Cohesive Zone
        MPM.grid_denom_hmx[i,j] = 0.0
        MPM.grid_denom_binder[i,j] = 0.0
        MPM.grid_damage_hmx[i,j] = 0.0
        MPM.grid_damage_binder[i,j] = 0.0

        MPM.normal_error[i,j] = 0.0
        MPM.grid_contact_flag[i,j] = 0.0
        MPM.grid_hmx_CMZ_penalty[i,j] = ti.Vector.zero(ti.f64, 2)

        #Temperature 
        MPM.grid_dT_hmx[i,j] = 0.0
        MPM.grid_dT_binder[i,j] = 0.0
        MPM.grid_Cv_hmx[i,j] = 0.0
        MPM.grid_Cv_binder[i,j] = 0.0

#P2G
@ti.kernel
def P2G(MPM:ti.template(),
        Binder_mat:ti.template(),
        CP_HMX:ti.template(),
        taichi_num_threads:int):
    
    for thread_id in range(taichi_num_threads):
        # number of particles per thread
        np_thread = ti.cast((MPM.hmx_mat_points - 0.5) / taichi_num_threads, ti.int32) + 1
        for p in range(thread_id * np_thread, (thread_id + 1) * np_thread):
            if p >= MPM.hmx_mat_points: break
            base = (MPM.x_hmx[p] * MPM.inv_dx - 0.5).cast(ti.int32)
            fx = MPM.x_hmx[p] * MPM.inv_dx - base.cast(ti.f64)
            w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
            Jdet = MPM.F_hmx[p].determinant()
            
            ST, pressure, temperature, is_melt, gamma, dissipation, heat_cap,T_str_heat,T_pl_dis \
                = CP_HMX.CP_Anand_update_2d(p, thread_id, MPM.F_hmx[p], MPM.L_hmx[p], MPM.dt)
            # ST,temperature,heat_cap = test_stress(MPM.F_hmx[p])
            
            av_stress = CP_HMX.artificial_viscosity_2d(MPM.dx, MPM.p_rho_hmx, MPM.F_hmx[p], MPM.L_hmx[p])
            ST += av_stress * ti.Matrix.identity(ti.f64, 2)
            Total_temp = temperature + MPM.t_hmx[p]

            MPM.out_hmx[p][0] = ST[0,0]
            MPM.out_hmx[p][1] = ST[1,1]
            MPM.out_hmx[p][2] = ST[1,0]    
            MPM.out_hmx[p][3] = pressure
            MPM.out_hmx[p][4] = gamma
            MPM.out_hmx[p][5] = is_melt
            MPM.out_hmx[p][6] = T_str_heat
            MPM.out_hmx[p][7] = T_pl_dis
            MPM.out_hmx[p][8] = temperature

            affine_u = MPM.p_mass_hmx * MPM.L_hmx[p]
            for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
                offset = ti.Vector([i, j])
                dpos = (offset.cast(ti.f64) - fx) * MPM.dx
                weight = w[i][0] * w[j][1]
                d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
                MPM.grid_mv_hmx[base + offset] += weight * (MPM.p_mass_hmx * MPM.v_hmx[p] + affine_u @ dpos) 
                MPM.grid_F_int_hmx[base + offset] -= MPM.dt * Jdet * MPM.p_vol * ST @ d_weight
                MPM.grid_m_hmx[base + offset] += weight * MPM.p_mass_hmx
                MPM.grid_n_hmx_dw[base + offset] += MPM.p_mass_hmx * d_weight
                MPM.grid_Cv_hmx[base + offset] += weight * heat_cap * MPM.p_mass_hmx       
                ti.atomic_max(MPM.grid_dT_hmx[base + offset],Total_temp)

    for p in MPM.x_binder :
        base = (MPM.x_binder[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_binder[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        Jdet = MPM.F_binder[p].determinant()
        stress,temperature = Binder_mat.update_func(MPM.F_binder[p],p,MPM.L_binder[p])
        
        Total_temp = temperature + MPM.t_binder[p]
        
        MPM.out_binder[p][0] = stress[0,0]
        MPM.out_binder[p][1] = stress[1,1]
        MPM.out_binder[p][2] = stress[1,0]
        MPM.out_binder[p][3] = temperature 
        affine_u = MPM.p_mass_binder * MPM.L_binder[p]
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            dpos = (offset.cast(ti.f64) - fx) * MPM.dx
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            MPM.grid_mv_binder[base + offset] += weight * (MPM.p_mass_binder * MPM.v_binder[p] + affine_u @ dpos) 
            MPM.grid_F_int_binder[base + offset] -= MPM.dt * Jdet * MPM.p_vol * stress @ d_weight
            MPM.grid_m_binder[base + offset] += weight * MPM.p_mass_binder
            MPM.grid_n_binder_dw[base + offset] += MPM.p_mass_binder * d_weight
            MPM.grid_Cv_binder[base + offset] += weight * Binder_mat.cv * MPM.p_mass_binder
            ti.atomic_max(MPM.grid_dT_binder[base + offset],Total_temp)
             
            
@ti.kernel
def CMZ_update(MPM:ti.template(),
               Coh_const:ti.template()):       
    
    for p in MPM.x_CMZ_vertices_hmx:
        #Material_1 (HMX)
        base_hmx = (MPM.x_CMZ_vertices_hmx[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx_hmx = MPM.x_CMZ_vertices_hmx[p] * MPM.inv_dx - base_hmx.cast(ti.f64)
        w_hmx  = [0.5 * (1.5 - fx_hmx) ** 2, 0.75 - (fx_hmx - 1) ** 2, 0.5 * (fx_hmx - 0.5) ** 2]

        #Material_2 (Binder)
        base_binder = (MPM.x_CMZ_vertices_binder[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx_binder = MPM.x_CMZ_vertices_binder[p] * MPM.inv_dx - base_binder.cast(ti.f64)
        w_binder  = [0.5 * (1.5 - fx_binder) ** 2, 0.75 - (fx_binder - 1) ** 2, 0.5 * (fx_binder - 0.5) ** 2]

        sum_v_hmx,sum_v_binder = ti.Vector.zero(ti.f64, 2),ti.Vector.zero(ti.f64, 2)
        sum_weight_hmx,sum_weight_binder = 0.0, 0.0
        sum_t_hmx,sum_t_binder = 0.0, 0.0
        
        
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            weight_hmx = w_hmx[i][0] * w_hmx[j][1]
            weight_binder = w_binder[i][0] * w_binder[j][1]
            v_hmx,v_binder = ti.Vector.zero(ti.f64, 2),ti.Vector.zero(ti.f64, 2)
            t_hmx,t_binder = 0.0, 0.0
            
            if MPM.grid_m_hmx[base_hmx + offset]> 0.0:
                v_hmx = MPM.grid_mv_hmx[base_hmx + offset]/ MPM.grid_m_hmx[base_hmx + offset]
                t_hmx = MPM.grid_dT_hmx[base_hmx + offset] #/(MPM.grid_Cv_hmx[base_hmx + offset]) 
                sum_weight_hmx += weight_hmx

            if MPM.grid_m_binder[base_binder + offset]> 0.0:
                v_binder = MPM.grid_mv_binder[base_binder + offset] /MPM.grid_m_binder[base_binder + offset]
                t_binder = MPM.grid_dT_binder[base_binder + offset] #/(MPM.grid_Cv_binder[base_binder + offset])
                sum_weight_binder += weight_binder

            sum_v_hmx += weight_hmx * v_hmx
            sum_v_binder += weight_binder * v_binder
            sum_t_hmx += weight_hmx * t_hmx
            sum_t_binder += weight_binder * t_binder
            
        if sum_weight_hmx>0.0:
            MPM.x_CMZ_vertices_hmx[p] += MPM.dt * sum_v_hmx/sum_weight_hmx
            MPM.t_CMZ_vertices_hmx[p] = sum_t_hmx/sum_weight_hmx

        if sum_weight_binder>0.0:
            MPM.x_CMZ_vertices_binder[p] += MPM.dt * sum_v_binder/sum_weight_binder
            MPM.t_CMZ_vertices_binder[p] = sum_t_binder/sum_weight_binder
    #--------------------------------------------------------------------

    #Cohesive zone force
    #--------------------------------------------------------------------
    for p in MPM.CMZ_connectivity:
        #Track boundaries of binder 
        binder_i,binder_j = MPM.CMZ_connectivity[MPM.CMZ_pair[p][0]]
        centroid_binder = 0.5*(MPM.x_CMZ_vertices_binder[binder_i] + MPM.x_CMZ_vertices_binder[binder_j])
        temp_binder =  0.5*(MPM.t_CMZ_vertices_binder[binder_i] + MPM.t_CMZ_vertices_binder[binder_j])
    
        #-----------------------------------------------------------------------------
        #Assigned centoid of second material 
        hmx_i,hmx_j = MPM.CMZ_connectivity[MPM.CMZ_pair[p][1]]
        centroid_hmx = 0.5*(MPM.x_CMZ_vertices_hmx[hmx_i] + MPM.x_CMZ_vertices_hmx[hmx_j])
        temp_hmx =  1/2*(MPM.t_CMZ_vertices_hmx[hmx_i] + MPM.t_CMZ_vertices_hmx[hmx_j])

        #Normal surface calculation (outward surface normal)
        #-----------------------------------------------------------
        dx_binder = MPM.x_CMZ_vertices_binder[binder_j] - MPM.x_CMZ_vertices_binder[binder_i]
        dx_hmx =    MPM.x_CMZ_vertices_hmx[hmx_j] - MPM.x_CMZ_vertices_hmx[hmx_i]

        normal_hmx = ti.Vector([-dx_hmx[1],dx_hmx[0]]).normalized()
        tangent_hmx =  ti.Vector([dx_hmx[0],dx_hmx[1]]).normalized()
        normal_binder = ti.Vector([-dx_binder[1],dx_binder[0]]).normalized()
        tangent_binder =  ti.Vector([dx_binder[0],dx_binder[1]]).normalized()
        #Average normals
        normal =  0.5*(normal_hmx+normal_binder)
        tangent = 0.5*(tangent_hmx+tangent_binder)
        Coh_const.normal[p] = normal
        Coh_const.tangent[p] = tangent

        area = 0.5*(ti.sqrt(dx_hmx[0]**2 + dx_hmx[1]**2) + ti.sqrt(dx_binder[0]**2 + dx_binder[1]**2))
        #-----------------------------------------------------------
        #Separation (out - in) 
        sep = centroid_binder - centroid_hmx
        sep_n = sep.dot(normal)   #sep_n > 0 --> separation otherwise interpenetration 
        sep_t = sep.dot(tangent)  #sep_t always separation 
        
        #Average temperature
        av_temp = 0.5*(temp_binder + temp_hmx)
        #Effective traction/ effective separation
        traction = ti.Vector.zero(ti.f64, 2)
        eff_traction = 0.0
        sep_n_bar = 1/2 * (sep_n + ti.abs(sep_n))
        contact_flag = ti.math.sign(sep_n)

        #Cohesive zone not damaged
        if Coh_const.damage[p]<0.999:
            eff_traction,eff_sep = Coh_const.get_traction(sep_n_bar,sep_t,av_temp,p)
            if eff_sep>0.0:
                vec = (sep_n_bar*normal + sep_t *tangent).normalized()
                traction = eff_traction * vec
            else: 
                eff_traction = 0.0
        
        #sep_n_bar1 = 1/2 * (sep_n - ti.abs(sep_n))
        #force1 = 1000.0*sep_n_bar1*area*normal
        
        force = traction*area
        Coh_const.effective_traction[p] = eff_traction
        Coh_const.traction_force[p] = force
        Coh_const.disp_jump[p] = ti.Vector([sep_n,sep_t])
        #thermal_force = temp_jump * area * unit_conductivity * (1-Coh_const.damage[p])

        base_hmx = (centroid_hmx * MPM.inv_dx - 0.5).cast(ti.int32)
        fx_hmx = centroid_hmx * MPM.inv_dx - base_hmx.cast(ti.f64)
        w_hmx  = [0.5 * (1.5 - fx_hmx) ** 2, 0.75 - (fx_hmx - 1) ** 2, 0.5 * (fx_hmx - 0.5) ** 2]
        
        base_binder = (centroid_binder * MPM.inv_dx - 0.5).cast(ti.int32)
        fx_binder = centroid_binder * MPM.inv_dx - base_binder.cast(ti.f64)
        w_binder  = [0.5 * (1.5 - fx_binder) ** 2, 0.75 - (fx_binder - 1) ** 2, 0.5 * (fx_binder - 0.5) ** 2]
        
        #Need to check mass weights
        sum_mass_w_hmx,sum_mass_w_binder = 0.0,0.0
        for i,j in ti.static(ti.ndrange(3, 3)):
            offset = ti.Vector([i, j])
            weight_hmx = w_hmx[i][0] * w_hmx[j][1]
            weight_binder = w_binder[i][0] * w_binder[j][1]
            sum_mass_w_hmx += MPM.grid_m_hmx[base_hmx + offset] * weight_hmx
            sum_mass_w_binder += MPM.grid_m_binder[base_binder + offset] * weight_binder 

        for i, j in ti.static(ti.ndrange(3, 3)): 
            offset = ti.Vector([i, j])
            weight_hmx = w_hmx[i][0] * w_hmx[j][1]
            weight_binder = w_binder[i][0] * w_binder[j][1]
            mass_weight_hmx = MPM.grid_m_hmx[base_hmx + offset]/sum_mass_w_hmx
            mass_weight_binder = MPM.grid_m_binder[base_binder + offset]/sum_mass_w_binder

            #---HMX---#
            MPM.grid_hmx_CMZ_normal[base_hmx + offset] +=  weight_hmx * mass_weight_hmx * force.dot(normal)*normal
            MPM.grid_hmx_CMZ_tangential[base_hmx + offset] +=  weight_hmx * mass_weight_hmx * force.dot(tangent)*tangent
            MPM.grid_hmx_CMZ[base_hmx + offset] +=  weight_hmx * force * mass_weight_hmx
            
            #MPM.grid_contact_flag[base_hmx + offset] += weight_hmx * contact_flag * mass_weight_hmx
            MPM.grid_damage_hmx[base_hmx + offset] += weight_hmx * Coh_const.damage[p] * mass_weight_hmx
            MPM.grid_denom_hmx[base_hmx + offset] += weight_hmx * mass_weight_hmx
            #MPM.grid_hmx_CMZ_penalty[base_hmx + offset] += weight_hmx * mass_weight_hmx * force1.dot(normal)*normal
            
            #Normal based on the surface elements
            MPM.grid_n_hmx[base_hmx + offset] += weight_hmx * normal * mass_weight_hmx

            #---Binder---#
            MPM.grid_binder_CMZ_normal[base_binder + offset] -=  weight_binder * mass_weight_binder * force.dot(normal)*normal
            MPM.grid_binder_CMZ_tangential[base_binder + offset] -=  weight_binder * mass_weight_binder * force.dot(tangent)*tangent
            MPM.grid_binder_CMZ[base_binder + offset] -=  weight_binder * force * mass_weight_binder

            MPM.grid_damage_binder[base_binder + offset] += weight_binder * Coh_const.damage[p] * mass_weight_binder
            MPM.grid_denom_binder[base_binder + offset] += weight_binder * mass_weight_binder
            
            #Normal based on the surface elements
            MPM.grid_n_binder[base_binder + offset] -= weight_binder * normal * mass_weight_binder

#GRID UPDATE    
@ti.kernel
def Grid_update_with_CMZ(MPM:ti.template()):

    for i, j in MPM.grid_m_hmx:  
        
        MPM.grid_contact_flag[i, j] = 0.0 
        
        #Reset grid frictional heating forces
        MPM.grid_T_force_hmx[i,j] = 0.0
        MPM.grid_T_force_binder[i,j] = 0.0    

        #Apply internal forces
        MPM.grid_mv_hmx[i, j] +=  MPM.grid_F_int_hmx[i,j]
        MPM.grid_mv_binder[i, j] +=  MPM.grid_F_int_binder[i,j]
        
        #Normalize damage and contact flag
        if MPM.grid_denom_hmx[i,j] > 0.0:   
            MPM.grid_damage_hmx[i, j] = (1.0 / MPM.grid_denom_hmx[i, j]) * MPM.grid_damage_hmx[i, j]
            MPM.grid_n_hmx[i,j] = (1.0 / MPM.grid_denom_hmx[i, j]) * MPM.grid_n_hmx[i, j] 
            #MPM.grid_contact_flag[i, j] = (1.0 / MPM.grid_w_sum_hmx[i, j]) * MPM.grid_contact_flag[i, j] 
        
        if MPM.grid_denom_binder[i,j] > 0.0:   
            MPM.grid_damage_binder[i, j] = (1.0 / MPM.grid_denom_binder[i, j]) * MPM.grid_damage_binder[i, j] 
            MPM.grid_n_binder[i,j] = (1.0 / MPM.grid_denom_binder[i, j]) * MPM.grid_n_binder[i, j] 
        
        
        v_hmx = MPM.grid_mv_hmx[i, j]/MPM.grid_m_hmx[i,j]
        v_binder = MPM.grid_mv_binder[i, j]/MPM.grid_m_binder[i,j]
        
        #Add cohesive
        MPM.grid_mv_hmx[i, j] += MPM.dt * MPM.grid_hmx_CMZ[i,j] 
        MPM.grid_mv_binder[i, j] += MPM.dt * MPM.grid_binder_CMZ[i,j]

        #--------------------------------------------------------------------
        if MPM.grid_m_hmx[i,j] >0 and MPM.grid_m_binder[i,j] >0:
            n1_diff = MPM.grid_n_hmx_dw[i, j] - MPM.grid_n_binder_dw[i, j]
            n1 = n1_diff.normalized()
            m1v0_m0v1 = MPM.grid_m_binder[i, j] * MPM.grid_mv_hmx[i, j] - MPM.grid_m_hmx[i, j] * MPM.grid_mv_binder[i, j]
            
            if n1.dot(m1v0_m0v1) > 0: #INTERPENETRATION CONDITION
                f0  = -m1v0_m0v1 / (MPM.dt * (MPM.grid_m_hmx[i, j] + MPM.grid_m_binder[i, j]))
                f0n = n1.dot(f0)
                mu_MC = 0.3
                f0t = f0 - f0n * n1
                
                if f0t.norm() > mu_MC * abs(f0n):
                    f0t = mu_MC * ti.abs(f0n) * f0t.normalized() # Frictional force
                    t = f0t.normalized()
                    dv =  (t.dot(v_hmx) - t.dot(v_binder))
                    c_thermal1 = ti.abs(-0.5*dv* f0t.norm()* MPM.grid_damage_hmx[i,j]) 
                    c_thermal2 = ti.abs(-0.5*dv* f0t.norm()* MPM.grid_damage_binder[i,j]) 
                    MPM.grid_T_force_hmx[i,j] = c_thermal1
                    MPM.grid_T_force_binder[i,j] = c_thermal2

                # Apply contact force (normal + tangential reduced)
                MPM.grid_mv_hmx[i, j] += MPM.dt *(f0n * n1 + f0t*MPM.grid_damage_hmx[i,j])
                MPM.grid_mv_binder[i, j] -= MPM.dt *(f0n * n1 + f0t*MPM.grid_damage_binder[i,j])
                
                MPM.grid_contact_flag[i, j] = 1.0
                MPM.normal_error[i, j] = MPM.grid_hmx_CMZ_normal[i,j].norm()
            
            #else:
                #MPM.grid_mv_hmx[i, j] += MPM.dt * MPM.grid_hmx_CMZ_normal[i,j] 
                #MPM.grid_mv_binder[i, j] += MPM.dt * MPM.grid_binder_CMZ_normal[i,j]
        
        #--------------------------------------------------------------------
        #Apply cohesive forces 
        # MPM.grid_mv_hmx[i, j] += MPM.dt * MPM.grid_hmx_CMZ[i,j] 
        # MPM.grid_mv_binder[i, j] += MPM.dt * MPM.grid_binder_CMZ[i,j]
        #MPM.grid_mv_hmx[i, j] += MPM.dt * MPM.grid_hmx_CMZ_tangential[i,j] 
        #MPM.grid_mv_binder[i, j] += MPM.dt * MPM.grid_binder_CMZ_tangential[i,j]
        
        #--------------------------------------------------------------------
        
        #Boundary Conditions
        if MPM.grid_m_hmx[i, j] > 0.0: 
            MPM.grid_v_hmx[i, j] = (1 / MPM.grid_m_hmx[i, j]) * MPM.grid_mv_hmx[i, j] # Momentum to velocity
            MPM.grid_T_force_hmx[i,j] = (1 / MPM.grid_Cv_hmx[i,j]) * MPM.grid_T_force_hmx[i,j]
            dist_x = MPM.dx * ti.cast(i, ti.f64)
            dist_y = MPM.dx * ti.cast(j, ti.f64)
            if dist_x <          0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0 #boundary conditions
            if dist_x > MPM.l_edge - 0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0
            if dist_y <          0.5 * (MPM.l_edge - MPM.ly): MPM.grid_v_hmx[i, j][1] = 0.0

        if MPM.grid_m_binder[i, j] > 0.0: 
            
            MPM.grid_v_binder[i, j] = (1 / MPM.grid_m_binder[i, j]) * MPM.grid_mv_binder[i, j] # Momentum to velocity
            MPM.grid_T_force_binder[i,j] = (1 / MPM.grid_Cv_binder[i,j]) * MPM.grid_T_force_binder[i,j]
            dist_x = MPM.dx * ti.cast(i, ti.f64)
            dist_y = MPM.dx * ti.cast(j, ti.f64)
            if dist_x <          0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_binder[i, j][0] = 0.0 #boundary conditions
            if dist_x > MPM.l_edge - 0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_binder[i, j][0] = 0.0
            if dist_y <          0.5 * (MPM.l_edge - MPM.ly): MPM.grid_v_binder[i, j][1] = 0.0
    
@ti.kernel  
def G2P(MPM:ti.template(),CP_HMX:ti.template()):

    for p in MPM.x_hmx:
        base = (MPM.x_hmx[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_hmx[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        new_v = ti.Vector.zero(ti.f64, 2)
        new_L = ti.Matrix.zero(ti.f64, 2, 2)
        new_t = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            g_v = MPM.grid_v_hmx[base + offset]
            g_t = MPM.grid_T_force_hmx[base + offset]
            new_v += weight * g_v
            new_t += weight * g_t
            new_L += g_v.outer_product(d_weight)
        
        MPM.v_hmx[p], MPM.L_hmx[p] = new_v, new_L
        MPM.t_hmx[p] += MPM.dt * new_t
        MPM.x_hmx[p] += MPM.dt * MPM.v_hmx[p]
        MPM.F_hmx[p] += MPM.dt * (new_L @ MPM.F_hmx[p])
        CP_HMX.CP_Anand_save_state(p,MPM.t_hmx[p])
        #CP_HMX.CP_Anand_save_state(p,0.0)

    for p in MPM.x_binder:
        base = (MPM.x_binder[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_binder[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        new_v = ti.Vector.zero(ti.f64, 2)
        new_L = ti.Matrix.zero(ti.f64, 2, 2)
        new_t = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            g_v = MPM.grid_v_binder[base + offset]
            g_t = MPM.grid_T_force_binder[base + offset]
            new_v += weight * g_v
            new_t += weight * g_t
            new_L += g_v.outer_product(d_weight)
            
        MPM.v_binder[p], MPM.L_binder[p] = new_v, new_L
        MPM.t_binder[p] += MPM.dt * new_t
        MPM.x_binder[p] += MPM.dt * MPM.v_binder[p]
        MPM.F_binder[p] += MPM.dt * (new_L @ MPM.F_binder[p])

#Separated Interface
#----------------------------------------
@ti.kernel
def reset_two(MPM:ti.template()):   
    #Reset step
    for i, j in MPM.grid_m_hmx:
        
        #Kinematic vars
        MPM.grid_m_hmx[i, j] = 0.0
        MPM.grid_m_binder[i, j] = 0.0

        MPM.grid_mv_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_mv_binder[i, j] = ti.Vector.zero(ti.f64, 2)

        MPM.grid_v_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_v_binder[i, j] = ti.Vector.zero(ti.f64, 2)
        
        #Forces 
        MPM.grid_F_int_hmx[i,j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_F_int_binder[i,j] = ti.Vector.zero(ti.f64, 2)
       
        MPM.grid_n_hmx_dw[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_n_binder_dw[i, j] = ti.Vector.zero(ti.f64, 2)

        #Temperature 
        MPM.grid_dT_hmx[i,j] = 0.0
        MPM.grid_dT_binder[i,j] = 0.0
        MPM.grid_Cv_hmx[i,j] = 0.0
        MPM.grid_Cv_binder[i,j] = 0.0
  
@ti.kernel
def Grid_update_separated(MPM:ti.template()):

    for i, j in MPM.grid_m_hmx:  
        
        #Reset grid frictional heating forces
        MPM.grid_T_force_hmx[i,j] = 0.0
        MPM.grid_T_force_binder[i,j] = 0.0    

        #Apply internal forces
        MPM.grid_mv_hmx[i, j] +=  MPM.grid_F_int_hmx[i,j]
        MPM.grid_mv_binder[i, j] +=  MPM.grid_F_int_binder[i,j]
        
        #--------------------------------------------------------------------
        if MPM.grid_m_hmx[i,j] >0 and MPM.grid_m_binder[i,j] >0:
            n1_diff = MPM.grid_n_hmx_dw[i, j] - MPM.grid_n_binder_dw[i, j]
            n1 = n1_diff.normalized()
            m1v0_m0v1 = MPM.grid_m_binder[i, j] * MPM.grid_mv_hmx[i, j] - MPM.grid_m_hmx[i, j] * MPM.grid_mv_binder[i, j]
            
            if n1.dot(m1v0_m0v1) > 0: #INTERPENETRATION CONDITION
                f0  = -m1v0_m0v1 / (MPM.dt * (MPM.grid_m_hmx[i, j] + MPM.grid_m_binder[i, j]))
                f0n = n1.dot(f0)
                mu_MC = 0.3
                f0t = f0 - f0n * n1
                
                if f0t.norm() > mu_MC * abs(f0n):
                    f0t = mu_MC * ti.abs(f0n) * f0t.normalized() # Frictional force
                    t = f0t.normalized()
                    dv =  (t.dot(MPM.grid_mv_hmx[i, j]/MPM.grid_m_hmx[i,j]) - t.dot(MPM.grid_mv_binder[i, j]/MPM.grid_m_binder[i,j]))
                    c_thermal1 = ti.abs(-0.5*dv* f0t.norm()) 
                    c_thermal2 = ti.abs(-0.5*dv* f0t.norm()) 
                    MPM.grid_T_force_hmx[i,j] = c_thermal1
                    MPM.grid_T_force_binder[i,j] = c_thermal2

                MPM.grid_mv_hmx[i, j] += MPM.dt *(f0n * n1 + f0t)
                MPM.grid_mv_binder[i, j] -= MPM.dt *(f0n * n1 + f0t)
                
        #--------------------------------------------------------------------
        
        #Boundary Conditions
        if MPM.grid_m_hmx[i, j] > 0.0: 
            MPM.grid_v_hmx[i, j] = (1 / MPM.grid_m_hmx[i, j]) * MPM.grid_mv_hmx[i, j] # Momentum to velocity
            MPM.grid_T_force_hmx[i,j] = (1 / MPM.grid_Cv_hmx[i,j]) * MPM.grid_T_force_hmx[i,j]
            dist_x = MPM.dx * ti.cast(i, ti.f64)
            dist_y = MPM.dx * ti.cast(j, ti.f64)
            if dist_x <          0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0 #boundary conditions
            if dist_x > MPM.l_edge - 0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0
            if dist_y <          0.5 * (MPM.l_edge - MPM.ly): MPM.grid_v_hmx[i, j][1] = 0.0

        if MPM.grid_m_binder[i, j] > 0.0: 
            
            MPM.grid_v_binder[i, j] = (1 / MPM.grid_m_binder[i, j]) * MPM.grid_mv_binder[i, j] # Momentum to velocity
            MPM.grid_T_force_binder[i,j] = (1 / MPM.grid_Cv_binder[i,j]) * MPM.grid_T_force_binder[i,j]
            dist_x = MPM.dx * ti.cast(i, ti.f64)
            dist_y = MPM.dx * ti.cast(j, ti.f64)
            if dist_x <          0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_binder[i, j][0] = 0.0 #boundary conditions
            if dist_x > MPM.l_edge - 0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_binder[i, j][0] = 0.0
            if dist_y <          0.5 * (MPM.l_edge - MPM.ly): MPM.grid_v_binder[i, j][1] = 0.0

#Bonded Interface
#----------------------------------------
@ti.kernel
def reset_one(MPM:ti.template()):   
    #Reset step
    for i, j in MPM.grid_m_hmx:
        
        #Kinematic vars
        MPM.grid_m_hmx[i, j] = 0.0
        MPM.grid_mv_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_v_hmx[i, j] = ti.Vector.zero(ti.f64, 2)
        MPM.grid_F_int_hmx[i,j] = ti.Vector.zero(ti.f64, 2)

@ti.kernel
def P2G_one_grid(
    MPM:ti.template(),
    Binder_mat:ti.template(),
    CP_HMX:ti.template(),
    taichi_num_threads:int):

    for thread_id in range(taichi_num_threads):
        # number of particles per thread
        np_thread = ti.cast((MPM.hmx_mat_points - 0.5) / taichi_num_threads, ti.int32) + 1
        for p in range(thread_id * np_thread, (thread_id + 1) * np_thread):
            if p >= MPM.hmx_mat_points: break
            base = (MPM.x_hmx[p] * MPM.inv_dx - 0.5).cast(ti.int32)
            fx = MPM.x_hmx[p] * MPM.inv_dx - base.cast(ti.f64)
            w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
            Jdet = MPM.F_hmx[p].determinant()
            
            ST, pressure, temperature, is_melt, gamma, dissipation, heat_cap,T_str_heat,T_pl_dis \
                = CP_HMX.CP_Anand_update_2d(p, thread_id, MPM.F_hmx[p], MPM.L_hmx[p], MPM.dt)
            
            av_stress = CP_HMX.artificial_viscosity_2d(MPM.dx, MPM.p_rho_hmx, MPM.F_hmx[p], MPM.L_hmx[p])
            ST += av_stress * ti.Matrix.identity(ti.f64, 2)
            
            MPM.out_hmx[p][0] = ST[0,0]
            MPM.out_hmx[p][1] = ST[1,1]
            MPM.out_hmx[p][2] = ST[1,0]    
            MPM.out_hmx[p][3] = pressure
            MPM.out_hmx[p][4] = gamma
            MPM.out_hmx[p][5] = is_melt
            MPM.out_hmx[p][6] = T_str_heat
            MPM.out_hmx[p][7] = T_pl_dis
            MPM.out_hmx[p][8] = T_str_heat + T_pl_dis

            affine_u = MPM.p_mass_hmx * MPM.L_hmx[p]
            for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
                offset = ti.Vector([i, j])
                dpos = (offset.cast(ti.f64) - fx) * MPM.dx
                weight = w[i][0] * w[j][1]
                d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
                MPM.grid_mv_hmx[base + offset] += weight * (MPM.p_mass_hmx * MPM.v_hmx[p] + affine_u @ dpos) 
                MPM.grid_F_int_hmx[base + offset] -= MPM.dt * Jdet * MPM.p_vol * ST @ d_weight
                MPM.grid_m_hmx[base + offset] += weight * MPM.p_mass_hmx
                
    for p in MPM.x_binder :
        base = (MPM.x_binder[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_binder[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        Jdet = MPM.F_binder[p].determinant()
        stress,temperature = Binder_mat.update_func(MPM.F_binder[p],p,MPM.L_binder[p])
         
        MPM.out_binder[p][0] = stress[0,0]
        MPM.out_binder[p][1] = stress[1,1]
        MPM.out_binder[p][2] = stress[1,0]
        MPM.out_binder[p][3] = temperature 

        affine_u = MPM.p_mass_binder * MPM.L_binder[p]
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            dpos = (offset.cast(ti.f64) - fx) * MPM.dx
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            MPM.grid_mv_hmx[base + offset] += weight * (MPM.p_mass_binder * MPM.v_binder[p] + affine_u @ dpos) 
            MPM.grid_F_int_hmx[base + offset] -= MPM.dt * Jdet * MPM.p_vol * stress @ d_weight
            MPM.grid_m_hmx[base + offset] += weight * MPM.p_mass_binder
            
@ti.kernel
def Grid_update_bonded(MPM:ti.template()):

    for i, j in MPM.grid_m_hmx:  
        #Apply internal forces
        MPM.grid_mv_hmx[i, j] +=  MPM.grid_F_int_hmx[i,j]
        #--------------------------------------------------------------------
        #Boundary Conditions
        if MPM.grid_m_hmx[i, j] > 0.0: 
            MPM.grid_v_hmx[i, j] = (1 / MPM.grid_m_hmx[i, j]) * MPM.grid_mv_hmx[i, j] # Momentum to velocity
            dist_x = MPM.dx * ti.cast(i, ti.f64)
            dist_y = MPM.dx * ti.cast(j, ti.f64)
            if dist_x <          0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0 #boundary conditions
            if dist_x > MPM.l_edge - 0.5 * (MPM.l_edge - MPM.lx): MPM.grid_v_hmx[i, j][0] = 0.0
            if dist_y <          0.5 * (MPM.l_edge - MPM.ly): MPM.grid_v_hmx[i, j][1] = 0.0

@ti.kernel
def G2P_one_grid(MPM:ti.template(),CP_HMX:ti.template()):

    for p in MPM.x_hmx:
        base = (MPM.x_hmx[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_hmx[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        new_v = ti.Vector.zero(ti.f64, 2)
        new_L = ti.Matrix.zero(ti.f64, 2, 2)
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            g_v = MPM.grid_v_hmx[base + offset]
            new_v += weight * g_v
            new_L += g_v.outer_product(d_weight)

        MPM.v_hmx[p], MPM.L_hmx[p] = new_v, new_L
        MPM.x_hmx[p] += MPM.dt * MPM.v_hmx[p]
        MPM.F_hmx[p] += MPM.dt * (new_L @ MPM.F_hmx[p])
        #Update CP temperature dependence
        CP_HMX.CP_Anand_save_state(p,0.0)               

    for p in MPM.x_binder:
        base = (MPM.x_binder[p] * MPM.inv_dx - 0.5).cast(ti.int32)
        fx = MPM.x_binder[p] * MPM.inv_dx - base.cast(ti.f64)
        w  = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        dw = [(fx - 1.5) * MPM.inv_dx, 2.0 * MPM.inv_dx * (1.0 - fx), (fx - 0.5) * MPM.inv_dx]
        new_v = ti.Vector.zero(ti.f64, 2)
        new_L = ti.Matrix.zero(ti.f64, 2, 2)
        for i, j in ti.static(ti.ndrange(3, 3)): # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            weight = w[i][0] * w[j][1]
            d_weight = ti.Vector([dw[i][0] * w[j][1], w[i][0] * dw[j][1]])
            g_v = MPM.grid_v_hmx[base + offset]
            new_v += weight * g_v
            new_L += g_v.outer_product(d_weight)

        MPM.v_binder[p], MPM.L_binder[p] = new_v, new_L
        MPM.x_binder[p] += MPM.dt * MPM.v_binder[p]
        MPM.F_binder[p] += MPM.dt * (new_L @ MPM.F_binder[p])

#RUN
#------------------------------------------------------
def Run(MPM:Preprocess_MPM,
        CP_HMX:CP_Anand_HMX,
        Binder:Binder,
        Cohesive:Cohesive_law,
        Interface_type:str,
        taichi_num_threads:int,
        type:str):

    #Geometry not reset now 
    MPM.reset_simulation(CP_HMX=CP_HMX,v0=MPM.v0)
    #Cohesive zone geometry
    Binder.reset()
    if Cohesive:
        Cohesive.reset()
    
    if Interface_type=='Separated':
        Cohesive.damage.fill(1.0)

    print('Running simulation:',MPM.v_hmx.to_numpy().min())
    
    #folder to save results
    out_folder = f'./Output/sim_{type}_{Interface_type}/V0={MPM.v0}/'
    shutil.rmtree(out_folder, ignore_errors=True)
    os.makedirs(out_folder)
    MPM.save_state(Cohesive,Interface_type,0,out_folder)
    
    for iframe in range(1,MPM.saved_frames):
        time_start = perf_counter()
        for s in range(int(MPM.time_frame//MPM.dt)):
            
            if Interface_type=='Bonded':
                reset_one(MPM)
                P2G_one_grid(MPM,Binder,CP_HMX,taichi_num_threads) 
                Grid_update_bonded(MPM)
                G2P_one_grid(MPM,CP_HMX)
            else:
                reset_CMZ(MPM)
                P2G(MPM,Binder,CP_HMX,taichi_num_threads)  
                CMZ_update(MPM,Cohesive)
                Grid_update_with_CMZ(MPM)
                G2P(MPM,CP_HMX)
        
        #Save output files       
        print(iframe * MPM.time_frame,'ms \n','Sim took [s]:',perf_counter()-time_start)  
        MPM.save_state(Cohesive,Interface_type,iframe,out_folder)
