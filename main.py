import taichi as ti 
import yaml
from main_PBX import Run
from Preprocess import Preprocess_MPM
from utils import CP_Anand_HMX
from Material_law import Binder,Cohesive_law
import shutil
import argparse

if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["meso", "micro","mult"],default="mult")
    args = parser.parse_args()

    type = args.mode
    if type=='meso':
        inp = './Input/input_meso.yaml'
    elif type=='micro':
        inp = './Input/input_micro.yaml'
    elif type=='mult':
        inp = './Input/input_mult.yaml'
   
    ti.init(arch=ti.cuda, default_ip=ti.i32, default_fp=ti.f64, fast_math=False)
    print(f'Running simulation {type}')
    
    with open(inp, 'r') as file:
        Inp_file = yaml.safe_load(file)

    #Initialize MPM Program
    MPM = Preprocess_MPM(**Inp_file)
    # Crystal plasticity for HMX
    taichi_num_threads = 1024 # Manual memory allocation
    CP_HMX = CP_Anand_HMX.CP_Anand(n_particles=MPM.hmx_mat_points,taichi_num_threads=taichi_num_threads)
    # Binder material 
    Binder_mat = Binder(**Inp_file['Binder'],binder_particles=MPM.binder_mat_points,p_vol=MPM.p_vol,dt=MPM.dt)
    #Cohesive 
    if Inp_file['Interface']['type']=='Bonded':
        Coh_const = None
    else:
        Coh_const = Cohesive_law(n_elements=MPM.num_CMZ_ele,t_max=35.0,fail_sep=0.00462,crit_fraction=0.05)
    
    Run(MPM,CP_HMX,Binder_mat,Coh_const,Inp_file['Interface']['type'],taichi_num_threads,type)

