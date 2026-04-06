import taichi as ti
import numpy as np 
from scipy.interpolate import interp1d
from utils.utils import GaussPoints_export,visualize_lines
from matplotlib.path import Path
import pickle
from shapely.geometry import Polygon, box
from shapely import vectorized
#---------------------------------------
# units : mm, N, MPa, ms, g, K 
#---------------------------------------

@ti.data_oriented
class Preprocess_MPM:
    def __init__(self,Binder,HMX,Interface,MPM_config,Analysis_config,Geometry,Output):
        
        self.n_grid= MPM_config['n_grid']
        self.l_edge = MPM_config['l_edge']
        self.Points_per_cell = MPM_config['mat_points_per_cell']
        assert int(np.sqrt(self.Points_per_cell))**2 == self.Points_per_cell, 'Not valid material points number per cell'
        
        self.dt = Analysis_config['dt']
        self.v0 = Analysis_config['impact_V0']
        
        self.dx = self.l_edge / float(self.n_grid)
        self.inv_dx = float(self.n_grid) / self.l_edge
        self.lc = np.sqrt(2)*self.dx
    
        self.p_rho_hmx = HMX['p_rho']
        self.rotations = HMX['rotations']
        self.p_rho_binder = Binder['p_rho']

        self.p_vol = self.dx * self.dx / float(self.Points_per_cell)                             # volume particles
        self.p_mass_hmx = self.p_vol * self.p_rho_hmx                                            # mass particles in g
        self.p_mass_binder = self.p_vol * self.p_rho_binder

        self.lx = Geometry['length_x']
        self.ly = Geometry['length_y']
        self.radius = Geometry['radius']
        self.geo_file = Geometry['geo_file']


        self.r_theta = np.deg2rad(Geometry['r_theta'])
        
        self.saved_frames = Output['saved frames']
        self.time_frame = float(Output['time frame'])

        #Interface
        self.interface_type = Interface['type']
        print(f'--- Interface Type : {self.interface_type}')
        
        if self.interface_type=='CMZ' or self.interface_type=='Separated':
            self.cmz_points = Interface['num_points']

        #Create Geometry
        self.grid_nodes = ti.Vector.field(2,dtype=ti.f64,shape =(self.n_grid,self.n_grid))
        hmx,binder,cmz,cmz_cen_id = self.Create_geometry(Geometry['Domain'])
        self.hmx_mat_points = hmx.shape[0]
        self.binder_mat_points= binder.shape[0]       
        
        if self.interface_type=='CMZ' or self.interface_type=='Separated':
            self.assemble_CZ(cmz,cmz_cen_id)

        #Crystal rotations
        if self.rotations:
            self.hmx_rotations = ti.field(dtype=ti.f64,shape=(self.hmx_mat_points,3))
            self.hmx_rotations.from_numpy(np.load('./Input/Mult/rotations.npy'))
        else:
            self.hmx_rotations = ti.field(dtype=ti.f64,shape=(self.hmx_mat_points,3))
            self.hmx_rotations.fill(0)

        #Particle variables
        #---HMX---#
        self.x_hmx = ti.Vector.field(2, dtype=ti.f64, shape=self.hmx_mat_points)       # position
        self.v_hmx = ti.Vector.field(2, dtype=ti.f64, shape=self.hmx_mat_points)       # velocity
        self.L_hmx = ti.Matrix.field(2, 2, dtype=ti.f64, shape=self.hmx_mat_points)    # velocity gradient
        self.F_hmx = ti.Matrix.field(2, 2, dtype=ti.f64, shape=self.hmx_mat_points)    # deformation gradient
        #self.mat = ti.field(dtype=ti.f64,shape=self.hmx_mat_points)

        #---Binder---#
        self.x_binder = ti.Vector.field(2, dtype=ti.f64, shape=self.binder_mat_points)       # position
        self.v_binder = ti.Vector.field(2, dtype=ti.f64, shape=self.binder_mat_points)       # velocity
        self.L_binder = ti.Matrix.field(2, 2, dtype=ti.f64, shape=self.binder_mat_points)    # velocity gradient
        self.F_binder = ti.Matrix.field(2, 2, dtype=ti.f64, shape=self.binder_mat_points)    # deformation gradient
        
        # Additional fields for frictional temp
        if self.interface_type=='CMZ' or self.interface_type=='Separated':
            self.t_hmx = ti.field(dtype=ti.f64,shape=self.hmx_mat_points)                  
            self.t_binder = ti.field(dtype=ti.f64,shape=self.binder_mat_points)                  

        # Field to save results
        self.out_hmx = ti.Vector.field(9, dtype=ti.f64, shape=self.hmx_mat_points)
        self.out_binder = ti.Vector.field(4, dtype=ti.f64, shape=self.binder_mat_points)
        
        #Grid variables tentative
        if self.interface_type=='CMZ' or self.interface_type=='Separated':
            self.grid_contact_flag = ti.field(dtype=ti.f64,shape=(self.n_grid, self.n_grid))
            self.grid_damage_hmx = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_damage_binder = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            
            self.grid_denom_hmx = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_denom_binder = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_hmx_CMZ_penalty = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            
            self.grid_n_hmx = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_n_binder = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        
            self.grid_hmx_CMZ_normal = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_hmx_CMZ_tangential = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_hmx_CMZ = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))

            self.grid_binder_CMZ_normal = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_binder_CMZ_tangential = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_binder_CMZ = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        
            self.normal_error = ti.field(dtype=ti.f64,shape=(self.n_grid, self.n_grid))
        
        #Grid kinematic variables 
        #-- For bonded interface use only hmx grid
        self.grid_m_hmx = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        self.grid_mv_hmx = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        self.grid_v_hmx = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        self.grid_F_int_hmx = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))

        #For CMZ or separated interface use two grids
        if self.interface_type=='CMZ' or self.interface_type=='Separated':

            #Outward surface normals (dw from shape funcs)
            self.grid_n_hmx_dw = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_n_binder_dw = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))

            self.grid_m_binder = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_mv_binder = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_v_binder = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_F_int_binder = ti.Vector.field(2, dtype=ti.f64, shape=(self.n_grid, self.n_grid))

            #Temperature 
            self.grid_dT_hmx = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_Cv_hmx = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_T_force_hmx  = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
        
            self.grid_dT_binder = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_Cv_binder = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))
            self.grid_T_force_binder  = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid))

        #Reset fields
        self.x_hmx.from_numpy(hmx)
        self.x_binder.from_numpy(binder)
        
        self.F_hmx.fill([[1,0],[0,1]])
        self.F_binder.fill([[1,0],[0,1]])
         
    def Create_geometry(self,type):
        
        def gauss_points_unit_cell(k):
            xi, w = np.polynomial.legendre.leggauss(k)      
            x = 0.5 * (xi + 1.0)     # map to [0,1]
            pts = [(i, j) for i in x for j in x]
            return np.array(pts)
        
        points = np.zeros(shape=(self.Points_per_cell*self.n_grid**2,2)) 
        grid_points = np.zeros(shape=(self.n_grid,self.n_grid,2))         
        #gp = gauss_points_unit_cell(2)
        PPD = int(np.sqrt(self.Points_per_cell))
        k = 0
        for i in range(self.n_grid):
            for j in range(self.n_grid):
                xx = self.dx *np.array([i,j])
                for p_x in range(PPD):
                    for p_y in range(PPD):
                        points[k] = xx + np.array([(0.5+p_x)*self.dx/PPD, (0.5+p_y)*self.dx/PPD])
                        k+=1
                grid_points[i,j] = xx
        
        self.grid_nodes.from_numpy(grid_points)

        #Bounding Box
        y1 = 0.5 * (self.l_edge - self.ly)
        y2 = self.l_edge - 0.5 * (self.l_edge - self.ly)
        x1 = 0.5 * (self.l_edge - self.lx)
        x2 = self.l_edge - 0.5 * (self.l_edge - self.lx)
    
        if type == 'Meso':
            polygon = np.array([
                [0.55, 0.4],
                [0.35, 0.75],
                [0.45, 1.0],
                [0.8, 1.1],
                [1.0, 1.0],
                [1.1, 0.8],
                [1.0, 0.5],
                [0.55, 0.4]
                ])
        
            poly_path = Path(polygon)
            inside = poly_path.contains_points(points)
            hmx_points = points[inside]
            binder_points = points[~inside]

            #Boundaries
            y1 = 0.5 * (self.l_edge - self.ly)
            y2 = self.l_edge - 0.5 * (self.l_edge - self.ly)
            x1 = 0.5 * (self.l_edge - self.lx)
            x2 = self.l_edge - 0.5 * (self.l_edge - self.lx)
            
            mask_b = np.where((binder_points[:,0]>x1)&
                              (binder_points[:,0]<x2)&
                              (binder_points[:,1]>y1)&
                              (binder_points[:,1]<y2))[0]
            
            binder_points = binder_points[mask_b]


            print('HMX_particles:',hmx_points.shape[0], '\nPolymer_particles:',binder_points.shape[0])

            if self.interface_type=='CMZ' or self.interface_type=='Separated':
                #CMZ
                cumulative_distances = np.cumsum(np.sqrt(np.sum(np.diff(polygon, axis=0)**2, axis=1)))
                cumulative_distances = np.insert(cumulative_distances, 0, 0)  # Insert 0 at the beginning
                total_length = cumulative_distances[-1]
                new_cumulative_distances = np.linspace(0, total_length, self.cmz_points+1)

                # Interpolate the new points
                interp_func_x = interp1d(cumulative_distances, polygon[:, 0], kind='linear')
                interp_func_y = interp1d(cumulative_distances, polygon[:, 1], kind='linear')

                new_points_x = interp_func_x(new_cumulative_distances)
                new_points_y = interp_func_y(new_cumulative_distances)

                CMZ_points = np.vstack((new_points_x[:-1], new_points_y[:-1])).T
                centroid_id = np.stack((np.arange(0,self.cmz_points)[:-1],np.arange(0,self.cmz_points)[1:]),axis=1).astype(np.int32)
                centroid_id = np.concatenate((centroid_id,np.array([centroid_id[-1,1],0])[None]),axis=0).astype(np.int32)

        elif type=='Mult':

            with open(self.geo_file, 'rb') as f:
                loaded_list = pickle.load(f)

            mask = np.zeros(points.shape[0], dtype=bool)
            x = points[:, 0]
            y = points[:, 1]
            for polygon in loaded_list:
                mask |= vectorized.contains(polygon, x, y)
            
            # for polygon in loaded_list:
            #     poly_path = Path(polygon)
            #     mask |= poly_path.contains_points(points)
            
            hmx_points = points[mask]
            binder_points = points[~mask]
            #Boundaries
            y1 = 0.5 * (self.l_edge - self.ly)
            y2 = self.l_edge - 0.5 * (self.l_edge - self.ly)
            x1 = 0.5 * (self.l_edge - self.lx)
            x2 = self.l_edge - 0.5 * (self.l_edge - self.lx)
            
            mask_b = np.where((binder_points[:,0]>x1)&
                              (binder_points[:,0]<x2)&
                              (binder_points[:,1]>y1)&
                              (binder_points[:,1]<y2))[0]
            
            binder_points = binder_points[mask_b]
            
            print('HMX_particles:',hmx_points.shape[0], '\nPolymer_particles:',binder_points.shape[0])
            print('HMX Vol fraction:',hmx_points.shape[0]/(hmx_points.shape[0] + binder_points.shape[0]))

            #CMZ
            if self.interface_type=='CMZ' or self.interface_type=='Separated':
                #num_points = 200
                #CMZ_all = np.zeros((num_points*len(loaded_list),2))
                #CMZ_all_centroids = np.zeros((num_points*len(loaded_list),2),dtype=np.int32)
                CMZ_all = []
                CMZ_all_centroids = []
                icmz = 0 
                for polygon in loaded_list:
            
                    num_points = int(polygon.length/self.dx)

                    coords = np.array(polygon.exterior.coords)
                    #coords_poly = np.concatenate((coords,coords[0][None]))
                    cumulative_distances = np.cumsum(np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1)))
                    cumulative_distances = np.insert(cumulative_distances, 0, 0)  # Insert 0 at the beginning
                    total_length = cumulative_distances[-1]
                    new_cumulative_distances = np.linspace(0, total_length, num_points+1)

                    # Interpolate the new points
                    interp_func_x = interp1d(cumulative_distances, coords[:, 0], kind='linear')
                    interp_func_y = interp1d(cumulative_distances, coords[:, 1], kind='linear')

                    new_points_x = interp_func_x(new_cumulative_distances)
                    new_points_y = interp_func_y(new_cumulative_distances)

                    CMZ_points = np.vstack((new_points_x[:-1], new_points_y[:-1])).T
                    centroid_id = np.stack((np.arange(0,num_points)[:-1],np.arange(0,num_points)[1:]),axis=1).astype(np.int32)
                    centroid_id = np.concatenate((centroid_id,np.array([centroid_id[-1,1],0])[None]),axis=0).astype(np.int32)
                    
                    CMZ_all.append(CMZ_points)
                    CMZ_all_centroids.append(centroid_id + icmz)
                    icmz +=num_points
                    
                CMZ_all = np.concatenate(CMZ_all,axis=0)
                CMZ_all_centroids = np.concatenate(CMZ_all_centroids,axis=0) 

            return hmx_points,binder_points,CMZ_all,CMZ_all_centroids
            
        elif type=='Micro':
            
            line = np.array([
                [0.2, 1.0],
                [0.3, 0.6],
                [1.0, 0.2]
            ]) * self.lx + np.array(([x1,y1]))
            
            mask = np.zeros(points.shape[0], dtype=bool)
            # loop through each segment of the line
            for i in range(len(line) - 1):
                p1 = line[i]
                p2 = line[i + 1]
                
                # direction vector
                d = p2 - p1
                
                # vector from p1 to every grid point
                v_x = points[:,0] - p1[0]
                v_y = points[:,1] - p1[1]
                
                # cross product (d × v)
                cross = d[0]*v_y - d[1]*v_x
                
                # combine masks (points on right side → cross < 0)
                mask |= (cross < 0)

            hmx_points = points[~mask]
            binder_points = points[mask]
            #Boundaries
            
            
            mask_b = np.where((binder_points[:,0]>x1)&
                              (binder_points[:,0]<x2)&
                              (binder_points[:,1]>y1)&
                              (binder_points[:,1]<y2))[0]
            
            mask_h = np.where((hmx_points[:,0]>x1)&
                              (hmx_points[:,0]<x2)&
                              (hmx_points[:,1]>y1)&
                              (hmx_points[:,1]<y2))[0]
            
            binder_points = binder_points[mask_b]
            hmx_points = hmx_points[mask_h]
            
            #Void
            xc, yc = 0.6* self.l_edge, 0.55* self.l_edge   # circle center
            r = 0.05 * self.l_edge            # radius
            mask_circle = ((hmx_points[:,0] - xc)**2 + (hmx_points[:,1] - yc)**2) >= r**2  # True outside circle
            hmx_points = hmx_points[mask_circle]

            print('HMX_particles:',hmx_points.shape[0], '\nPolymer_particles:',binder_points.shape[0])
            if self.interface_type=='CMZ' or self.interface_type=='Separated':
                # Calculate cumulative distances along the boundary
                cumulative_distances = np.cumsum(np.sqrt(np.sum(np.diff(line, axis=0)**2, axis=1)))
                cumulative_distances = np.insert(cumulative_distances, 0, 0)  # Insert 0 at the beginning
                total_length = cumulative_distances[-1]
                new_cumulative_distances = np.linspace(0, total_length, self.cmz_points+1)

                # Interpolate the new points
                interp_func_x = interp1d(cumulative_distances, line[:, 0], kind='linear')
                interp_func_y = interp1d(cumulative_distances, line[:, 1], kind='linear')

                new_points_x = interp_func_x(new_cumulative_distances)
                new_points_y = interp_func_y(new_cumulative_distances)

                CMZ_points = np.vstack((new_points_x[:-1], new_points_y[:-1])).T[::-1]
                centroid_id = np.stack((np.arange(0,self.cmz_points)[:-1],np.arange(0,self.cmz_points)[1:]),axis=1).astype(np.int32)

        if self.interface_type=='Bonded':    
            return hmx_points,binder_points,None,None
        else:
            return hmx_points,binder_points,CMZ_points,centroid_id
       

    @ti.kernel
    def reset(self,CP_HMX:ti.template()): #type:ignore
        CP_HMX.CP_Anand_init(self.hmx_rotations)
    
    def assemble_CZ(self,points,centroid_id):    
        #assert centroid_id.shape[0]==self.num_CMZ_ele, 'Check number of CMZ elements'
        self.num_CMZ_vertices = points.shape[0]
        self.num_CMZ_ele = centroid_id.shape[0]
        #Cohesive elements
        self.x_CMZ_vertices_hmx = ti.Vector.field(2, dtype=ti.f64, shape=self.num_CMZ_vertices) 
        self.x_CMZ_vertices_binder = ti.Vector.field(2, dtype=ti.f64, shape=self.num_CMZ_vertices) 
        
        self.t_CMZ_vertices_hmx = ti.field(dtype=ti.f64, shape=self.num_CMZ_vertices) 
        self.t_CMZ_vertices_binder = ti.field(dtype=ti.f64, shape=self.num_CMZ_vertices) 
        
        self.x_CMZ_centroid_hmx = ti.Vector.field(2, dtype=ti.f64, shape=self.num_CMZ_vertices) 
        self.x_CMZ_centroid_binder = ti.Vector.field(2, dtype=ti.f64, shape=self.num_CMZ_vertices) 
        
        self.CMZ_connectivity = ti.Vector.field(2,dtype=ti.int32, shape=self.num_CMZ_ele)
        self.CMZ_pair = ti.Vector.field(2,dtype=ti.int32, shape=self.num_CMZ_ele)
        self.x_CMZ_vertices_hmx.from_numpy(points)
        self.x_CMZ_vertices_binder.from_numpy(points)
        
        #Cohesive elements
        self.CMZ_connectivity.from_numpy(centroid_id) 
        self.CMZ_pair.from_numpy(np.tile(np.arange(self.num_CMZ_ele,dtype=np.int32),[2,1]).T)
     
    def reset_simulation(self,CP_HMX,v0):

        self.reset(CP_HMX)        
        self.v_binder.fill(ti.Vector([0.0, v0]))
        self.v_hmx.fill(ti.Vector([0.0, v0]))
    
        self.x0_hmx = self.x_hmx.to_numpy()
        self.x0_binder = self.x_binder.to_numpy()
        
    def save_state(self,CMZ_law,Interface_type,iframe,file):
        
        if Interface_type=='CMZ' or Interface_type=='Separated':
            data_hmx = np.concatenate((self.x_hmx.to_numpy(),self.out_hmx.to_numpy(),self.t_hmx.to_numpy()[:,None]),axis=1)
            data_binder = np.concatenate((self.x_binder.to_numpy(),self.out_binder.to_numpy(),self.t_binder.to_numpy()[:,None]),axis=1)
        else:
            data_hmx = np.concatenate((self.x_hmx.to_numpy(),self.out_hmx.to_numpy()),axis=1)
            data_binder = np.concatenate((self.x_binder.to_numpy(),self.out_binder.to_numpy()),axis=1)
        
        np.save(file+f'/hmx_{iframe}.npy',data_hmx)
        np.save(file+f'/binder_{iframe}.npy',data_binder)

        if Interface_type=='Bonded':
            pass
        else:
            coh_centroids_hmx = 1/2*(self.x_CMZ_vertices_hmx.to_numpy()[self.CMZ_connectivity.to_numpy()[:,0]] +
                                    self.x_CMZ_vertices_hmx.to_numpy()[self.CMZ_connectivity.to_numpy()[:,1]])
            coh_centroids_binder = 1/2*(self.x_CMZ_vertices_binder.to_numpy()[self.CMZ_connectivity.to_numpy()[:,0]] +
                                    self.x_CMZ_vertices_binder.to_numpy()[self.CMZ_connectivity.to_numpy()[:,1]])
            
            data_cohesive = np.concatenate((coh_centroids_hmx,
                                            CMZ_law.damage.to_numpy()[:,None],
                                            CMZ_law.temperature.to_numpy()[:,None]),axis=1)
    
            np.save(file+f'/cohesive_{iframe}.npy',data_cohesive)

        #self.get_rotation()
        # field_data_hmx = {
        #     'displacement':np.concatenate((self.x_hmx.to_numpy()-self.x0_hmx,np.zeros((self.hmx_mat_points,1))),axis=1),
        #     'stress_xx':self.out_hmx.to_numpy()[:,0],
        #     'stress_yy':self.out_hmx.to_numpy()[:,1],
        #     'stress_xy':self.out_hmx.to_numpy()[:,2],
        #     # 'pressure':self.out_hmx.to_numpy()[:,3],
        #     # 'e_pl':self.out_hmx.to_numpy()[:,4],
        #     # 'melt_flag':self.out_hmx.to_numpy()[:,5],
        #     # 'temp_str_heat':self.out_hmx.to_numpy()[:,6],
        #     # 'temp_pl':self.out_hmx.to_numpy()[:,7],
        #     # 'temp_friction':self.t_hmx.to_numpy(),
        #     'temp_total':self.out_hmx.to_numpy()[:,8]+self.t_hmx.to_numpy(),
        #     'velocity':self.v_hmx.to_numpy(),
        #     #'rotation': self.theta,
        # }
        # field_data_binder = {
        #     'displacement':np.concatenate((self.x_binder.to_numpy()-self.x0_binder,np.zeros((self.binder_mat_points,1))),axis=1),
        #     'stress_xx':self.out_binder.to_numpy()[:,0],
        #     'stress_yy':self.out_binder.to_numpy()[:,1],
        #     'stress_xy':self.out_binder.to_numpy()[:,2],
        #     'velocity':self.v_binder.to_numpy(),
        #     'temp_raw':self.out_binder.to_numpy()[:,3],
        #     'temp_friction':self.t_binder.to_numpy(),
        #     'total_temp':self.t_binder.to_numpy()+self.out_binder.to_numpy()[:,3],
        #     'energy':Binder.CCE.to_numpy()
        # }
        # field_data_cohesive_elements = {
        #     'disp_jump': Coh_const.disp_jump.to_numpy(),
        #     'force': np.hstack((Coh_const.traction_force.to_numpy(),np.zeros((Coh_const.traction_force.to_numpy().shape[0],1)))),
        #     'effective_traction': Coh_const.effective_traction.to_numpy(),
        #     'normal_vec':np.hstack((Coh_const.normal.to_numpy(),np.zeros((Coh_const.normal.to_numpy().shape[0],1)))),
        #     'tangent_vec':np.hstack((Coh_const.tangent.to_numpy(),np.zeros((Coh_const.tangent.to_numpy().shape[0],1)))),
        #     'damage':Coh_const.damage.to_numpy(),
        #     'temperature':Coh_const.temperature.to_numpy()
        # }

        # field_data_grid_nodes = {
        #     'error':self.normal_error.to_numpy().reshape(-1,),
        #     'contact_flag':self.grid_contact_flag.to_numpy().reshape(-1,),
            #'cmz':self.grid_binder_CMZ.to_numpy().reshape(-1,2),
            #'cmz_normal':self.grid_binder_CMZ_normal.to_numpy().reshape(-1,2),
            #'cmz_tang':self.grid_binder_CMZ_tangential.to_numpy().reshape(-1,2),
            #'penal':self.grid_hmx_CMZ_penalty.to_numpy().reshape(-1,2),
            # 'cmz_normal_hmx':self.grid1_cohesive_force_n.to_numpy().reshape(-1,2),
            # 'cmz_normal_binder':self.grid2_cohesive_force_n.to_numpy().reshape(-1,2),
            # 'cmz_tangent_hmx':self.grid1_cohesive_force_t.to_numpy().reshape(-1,2),
            #'normal':np.hstack((self.grid_n_hmx.to_numpy().reshape(-1,2),np.zeros((self.grid_n_binder_dw.to_numpy().reshape(-1,2).shape[0],1)))),
            #'normal_dw':np.hstack((self.grid_n_binder_dw.to_numpy().reshape(-1,2),np.zeros((self.grid_n_binder_dw.to_numpy().reshape(-1,2).shape[0],1))))
            # 'Frict':self.grid_T_force_hmx.to_numpy().reshape(-1,),
        #    }

        # coh_centroids_hmx = 1/2*(self.x_coh_hmx.to_numpy()[self.ti_centroids.to_numpy()[:,0]] + self.x_coh_hmx.to_numpy()[self.ti_centroids.to_numpy()[:,1]])
        # coh_centroids_binder = 1/2*(self.x_coh_binder.to_numpy()[self.ti_centroids.to_numpy()[:,0]] + self.x_coh_binder.to_numpy()[self.ti_centroids.to_numpy()[:,1]])

        #GaussPoints_export(self.x_hmx.to_numpy(),field_data_hmx,iframe,fname=file,name='hmx')
        #GaussPoints_export(self.x_binder.to_numpy(),field_data_binder,iframe,fname=file,name='binder')

        #GaussPoints_export(self.x_CMZ_vertices_hmx.to_numpy(),{},iframe,fname=file,name='cohesive_v')
        #GaussPoints_export(coh_centroids_hmx,{},iframe,fname=file,name='cohesive_C')
        #GaussPoints_export(self.grid_nodes.to_numpy().reshape(-1,2),field_data_grid_nodes,iframe,fname=file,name='grid_nodes')

        #visualize_lines(coh_centroids_hmx,coh_centroids_binder,self.CMZ_pair.to_numpy(),iframe,fname=file+f'/cohesive1',name='edges')
        
    
