import cv2
import matplotlib.pyplot as plt
import numpy as np 
import matplotlib.animation as animation
import os 
import vtk
import shutil

'''
Utils funs for geometry and plotting 
'''

def get_crystals(img,damage=False,cls=False):
    # Read the grayscale image
    image = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    #Crop 
    image = cv2.resize(image, (1000, 1000))
    #_, binary_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, binary_image = cv2.threshold(image,50,255,cv2.THRESH_BINARY_INV)
    
    #binary_image = binary_image[10:990,10:990]
    
    # Label connected components
    if cls:
        num_labels, labeled_image = cv2.connectedComponents(binary_image)
        # Create a random color map for assigning different pixel values
        color_map = np.random.randint(0, 255, (num_labels, 3))

        # Assign different pixel values to each grain
        result_image = np.zeros((*binary_image.shape,3))
        for label in range(1, num_labels):
            result_image[labeled_image == label] = color_map[label]
        plt.imshow(result_image.astype(int))
        plt.axis('off')
        plt.savefig('./Results/crystals.png')
        return binary_image,labeled_image
    if damage:
        _, binary_image_2 = cv2.threshold(image,100,255,cv2.THRESH_BINARY_INV)
        _, binary_image_3 = cv2.threshold(image,10,255,cv2.THRESH_BINARY_INV)
        binary_image_2 = binary_image_2[10:990,10:990]
        binary_image_3 = binary_image_3[10:990,10:990]
        dmg_HMX = (binary_image-binary_image_3)//1.5
        dmg_binder = (binary_image_2-binary_image)//4
        out = dmg_HMX+binary_image_3+dmg_binder
        return out,None
    else:
        return binary_image,None

def load_geo(n_particles_HMX,
             n_particles_binder,
             n_grid,
             dx,
             damage=False,
             cls=False):
    
    img_geo,img_labels = get_crystals('test1.png',damage,cls)
    geo_f = np.flip(img_geo/255,0)
    if cls:
        mat_f = np.flip(img_labels,0)
        crystals_HMX = np.zeros((n_particles_HMX),dtype=np.int32)

    xx_binder = np.zeros((n_particles_binder,2))
    xx_HMX = np.zeros((n_particles_HMX,2))

    if damage:
        damage_HMX = np.zeros((n_particles_HMX))
        damage_binder = np.zeros((n_particles_binder))

    gp_pos = np.sqrt(3.0) / 6.0
    gp = dx * np.array([[0.5 - gp_pos, 0.5 - gp_pos],
                        [0.5 - gp_pos, 0.5 + gp_pos],
                        [0.5 + gp_pos, 0.5 - gp_pos],
                        [0.5 + gp_pos, 0.5 + gp_pos]])
    p_HMX = 0
    p_binder = 0
    l_edge = 1.7e-4 # size background mesh
    p_x    = 1.5e-4 # width solid
    p_y    = 1.5e-4 # heigth solid
    x1 = 1/2 * (l_edge - p_x)
    x2 = l_edge - 1/2 * (l_edge - p_x)
    y1 = 1/2 * (l_edge - p_y)
    y2 = l_edge - 1/2 * (l_edge - p_y)
    
    #color_map = np.random.randint(0, 255, (mat_f.max(), 3))
    for i, j in np.ndindex(n_grid, n_grid):
      xx = np.array([dx * float(i), dx * float(j)])
      for q in range(4):
        indx = np.round((xx + gp[q])/(n_grid*dx)*geo_f.shape[0]-1).astype(np.int32)
        val = geo_f[indx[1],indx[0]]
        if cls: mat = mat_f[indx[1],indx[0]]
        xi = xx + gp[q]
        if xi[0] > x1 and xi[0] < x2 and xi[1] > y1 and xi[1] < y2:
            if val >= 0.5:
                if val!=1.0: damage_HMX[p_HMX]=1.0
                xx_HMX[p_HMX] = xx + gp[q]
                if cls: crystals_HMX[p_HMX] = mat
                p_HMX   += 1
            elif val < 0.5:
                if val!=0.0: damage_binder[p_binder]=1.0
                xx_binder[p_binder] = xx + gp[q]
                p_binder   += 1
    print(p_HMX,p_binder)
    if cls:
        return xx_HMX,crystals_HMX,xx_binder
    if damage:
        return xx_HMX,xx_binder,damage_HMX,damage_binder
    else:
        return xx_HMX,xx_binder
    
def rotate_crystals(c_HMX):
    euler_angles = np.zeros((c_HMX.shape[0],3),dtype=np.float64)
    unique_crystals = c_HMX.max()
    for i in range(unique_crystals):
        idx = np.where(c_HMX==i)[0]
        euler_angles[idx] = np.random.uniform(-2*np.pi,2*np.pi,3)
    return euler_angles

#Visualization
#--------------------------------------------------
def GaussPoints_export(Particles:np.ndarray,
                       Val:np.ndarray,
                       inc:int,
                       fname,
                       name:str):
    #Val = Val.reshape(-1,1)
    points = vtk.vtkPoints()
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    for field_name in Val:
        num_components = Val[field_name].shape[1] if len(Val[field_name].shape) > 1 else 1
        values_array = vtk.vtkDoubleArray()
        values_array.SetNumberOfComponents(num_components)
        # values_array.SetNumberOfComponents(1)
        values_array.SetName(field_name)
        # for val in Val[field_name]:
        #     values_array.InsertNextValue(val)
        for val in Val[field_name]:
            if num_components == 1:
                values_array.InsertNextValue(val)
            else:
                values_array.InsertNextTuple(val)
        polydata.GetPointData().AddArray(values_array)
        
    for Id, particle in enumerate(Particles):
        points.InsertNextPoint(particle[0], particle[1], 0.0)
        
    writer = vtk.vtkPolyDataWriter()
    fname = f'./{fname}/{name}_particle_data{inc}.vtk'
    writer.SetFileName(fname)
    writer.SetInputData(polydata)
    writer.Write()

def visualize_lines(set1_points,set2_points,edges,inc,fname,name):

    vtk_points = vtk.vtkPoints()
    for point in np.vstack((set2_points,set1_points)):
        vtk_points.InsertNextPoint(point[0],point[1],0.0)

    # Create a vtkCellArray to store the lines
    vtk_lines = vtk.vtkCellArray()
    # plt.figure()
    for edge in edges:
        line = vtk.vtkLine()
        # Adjust indices for Set 2 points
        line.GetPointIds().SetId(0, edge[0])  # Index in Set 1
        line.GetPointIds().SetId(1, edge[1] + len(set1_points))  # Index in Set 2
        vtk_lines.InsertNextCell(line)
        
        plt.plot([set2_points[edge[0],0],set1_points[edge[1],0]],
                 [set2_points[edge[0],1],set1_points[edge[1],1]])
        #print(edge[0],edge[1] + len(set1_points))

    # Create a vtkPolyData object to store points and lines
    poly_data = vtk.vtkPolyData()
    poly_data.SetPoints(vtk_points)
    poly_data.SetLines(vtk_lines)

    # Write the data to a .vtk file
    writer = vtk.vtkPolyDataWriter()
    fname = fname + f'{name}_particle_data{inc}.vtk'
    writer.SetFileName(fname)
    writer.SetInputData(poly_data)
    writer.Write()

def save(field,i_frame,folder):

    field_data_hmx = {
        'displacement':field.x_hmx.to_numpy()-x0_hmx,
        'stress_xx':field.result_viz_hmx.to_numpy()[:,0],
        'stress_yy':field.result_viz_hmx.to_numpy()[:,1],
        'stress_xy':field.result_viz_hmx.to_numpy()[:,2],
        'velocity':field.v_hmx.to_numpy(),
        'temp':field.t_hmx.to_numpy()
        }
        
    field_data_binder = {
        'displacement':field.x_binder.to_numpy()-x0_binder,
        'stress_xx':field.result_viz_binder.to_numpy()[:,0],
        'stress_yy':field.result_viz_binder.to_numpy()[:,1],
        'stress_xy':field.result_viz_binder.to_numpy()[:,2],
        'velocity':field.v_binder.to_numpy(),
        'temp':field.t_binder.to_numpy(),
        'energy':Binder_mat.energy.to_numpy()
        }
    field_data_cohesive_elements = {
        'disp_jump': Coh_const.disp_jump.to_numpy(),
        'force': np.hstack((Coh_const.traction_force.to_numpy(),np.zeros((Coh_const.traction_force.to_numpy().shape[0],1)))),
        'effective_traction': Coh_const.effective_traction.to_numpy(),
        'normal_vec':np.hstack((Coh_const.normal.to_numpy(),np.zeros((Coh_const.normal.to_numpy().shape[0],1)))),
        'tangent_vec':np.hstack((Coh_const.tangent.to_numpy(),np.zeros((Coh_const.tangent.to_numpy().shape[0],1)))),
        'velocity_hmx':1/2*(field.v_coh_hmx.to_numpy()[field.ti_centroids.to_numpy()[:,0]] + field.v_coh_hmx.to_numpy()[field.ti_centroids.to_numpy()[:,1]]),
        'velocity_binder':1/2*(field.v_coh_binder.to_numpy()[field.ti_centroids.to_numpy()[:,0]] + field.v_coh_binder.to_numpy()[field.ti_centroids.to_numpy()[:,1]]),
        'damage':Coh_const.damage.to_numpy(),
        'temp_jump':field.t_jump.to_numpy()
        }
    
    field_data_grid_nodes = {
        'grid_v_hmx':field.grid1_v.to_numpy().reshape(-1,2),
        'grid_v_binder':field.grid2_v.to_numpy().reshape(-1,2),
        'grid_n_hmx':field.grid1_n.to_numpy().reshape(-1,2),
        'grid_n_binder':field.grid2_n.to_numpy().reshape(-1,2),
        'contact_flag':field.grid_contact_flag.to_numpy().reshape(-1,),
        'grid1_fn':field.grid1_cohesive_force_n.to_numpy().reshape(-1,2),
        'grid1_ft':field.grid1_cohesive_force_t.to_numpy().reshape(-1,2),
        'grid2_fn':field.grid2_cohesive_force_n.to_numpy().reshape(-1,2),
        'grid2_ft':field.grid2_cohesive_force_t.to_numpy().reshape(-1,2),
        'grid1_damage':field.grid1_damage.to_numpy().reshape(-1,),
        'grid2_damage':field.grid2_damage.to_numpy().reshape(-1,),
        'grid_cont_force':field.grid_correction_force.to_numpy().reshape(-1,2)
        }
    coh_centroids_hmx = 1/2*(field.x_coh_hmx.to_numpy()[field.ti_centroids.to_numpy()[:,0]] + field.x_coh_hmx.to_numpy()[field.ti_centroids.to_numpy()[:,1]])
    coh_centroids_binder = 1/2*(field.x_coh_binder.to_numpy()[field.ti_centroids.to_numpy()[:,0]] + field.x_coh_binder.to_numpy()[field.ti_centroids.to_numpy()[:,1]])
    GaussPoints_export(field.x_hmx.to_numpy(),field_data_hmx,i_frame,fname=folder,name='hmx')
    GaussPoints_export(field.x_binder.to_numpy(),field_data_binder,i_frame,fname=folder,name='binder')
    GaussPoints_export(coh_centroids_hmx,field_data_cohesive_elements,i_frame,fname=folder,name='cohesive_hmx')
    #GaussPoints_export(coh_centroids_binder,field_data_cohesive_elements,iframe,fname='results',name='cohesive_binder')
    #GaussPoints_export(MPM.grid_nodes.to_numpy().reshape(-1,2),field_data_grid_nodes,iframe,fname='results',name='grid_nodes')
    #visualize_lines(coh_centroids_hmx,coh_centroids_binder,MPM.pair_idx.to_numpy(),iframe,fname='results',name='edges')

if __name__ =='__main__':

    n_particles_binder = 142254
    n_particles_HMX    = 62050
    n_grid = 256
    dx =  1.7e-4 / float(n_grid)
    xx_HMX,xx_binder = load_geo(n_particles_HMX,n_particles_binder,n_grid,dx)
    np.savetxt('coords_HMX.csv',xx_HMX,delimiter=',')
    np.savetxt('coords_binder.csv',xx_binder,delimiter=',')
    # import alphashape
    # alpha = 0.95 * alphashape.optimizealpha(xx_HMX)
    # hull = alphashape.alphashape(xx_HMX, alpha)
    # hull_pts = hull.exterior.coords.xy

    # fig, ax = plt.subplots()
    # ax.scatter(hull_pts[0], hull_pts[1], color='red') 
    # plt.show()
    # #visualize(xx_HMX,c_HMX,xx_binder)
    # angles = rotate_crystals(c_HMX)
    # a=1
    #save_vtk('vtk_3')