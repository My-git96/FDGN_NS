import numpy as np
from torch_geometric.data import Data
from enum import IntEnum
import torch
from torch_scatter import scatter,scatter_add,scatter_mean
import torch.nn.functional as F
import os
import math
from Extract_mesh.write_tec import write_u_tecplotzone,write_uvp_tecplotzone


class NodeType(IntEnum):
    CUT1TO1 = -1
    NORMAL = 0
    WALL = 2
    SYMMETRY = 3
    FARFIELD = 4
    INFLOW = 5
    OUTFLOW = 6
    PRESS_POINT = 7




def calc_cell_centered_with_node_attr(
    node_attr, cells_node, cells_index, reduce="mean", map=True
):
    if cells_node.shape != cells_index.shape:
        raise ValueError("wrong cells_node/cells_index dim")

    if len(cells_node.shape) > 1:
        cells_node = cells_node.view(-1)

    if len(cells_index.shape) > 1:
        cells_index = cells_index.view(-1)

    if map:
        mapped_node_attr = node_attr[cells_node]
    else:
        mapped_node_attr = node_attr

    cell_attr = scatter(src=mapped_node_attr, index=cells_index, dim=0, reduce=reduce)

    return cell_attr


def calc_node_centered_with_cell_attr(
    cell_attr, cells_node, cells_index, reduce="mean", map=True
):
    if cells_node.shape != cells_index.shape:
        raise ValueError(f"wrong cells_node/cells_index dim ")

    if len(cells_node.shape) > 1:
        cells_node = cells_node.view(-1)

    if len(cells_index.shape) > 1:
        cells_index = cells_index.view(-1)

    if map:
        maped_cell_attr = cell_attr[cells_index]
    else:
        maped_cell_attr = cell_attr

    cell_attr = scatter(src=maped_cell_attr, index=cells_node, dim=0, reduce=reduce)

    return cell_attr


# see https://github.com/sungyongs/dpgn/blob/master/utils.py
def decompose_and_trans_node_attr_to_cell_attr_graph(
    graph, has_changed_node_attr_to_cell_attr
):
    # graph: torch_geometric.data.data.Data
    # TODO: make it more robust
    x, edge_index, edge_attr, face, global_attr, mask_cell_interior = (
        None,
        None,
        None,
        None,
        None,
        None,
    )

    for key in graph.keys():
        if key == "x":
            x = graph.x  # avoid exception
        elif key == "edge_index":
            edge_index = graph.edge_index
        elif key == "edge_attr":
            edge_attr = graph.edge_attr
        elif key == "global_attr":
            global_attr = graph.global_attr
        elif key == "face":
            face = graph.face
        elif key == "mask_cell_interior":
            mask_cell_interior = graph.mask_cell_interior
        else:
            pass

    return (x, edge_index, edge_attr, face, global_attr, mask_cell_interior)


# see https://github.com/sungyongs/dpgn/blob/master/utils.py
def copy_geometric_data(graph, has_changed_node_attr_to_cell_attr):
    """return a copy of torch_geometric.data.data.Data
    This function should be carefully used based on
    which keys in a given graph.
    """
    (
        node_attr,
        edge_index,
        edge_attr,
        face,
        global_attr,
        mask_cell_interior,
    ) = decompose_and_trans_node_attr_to_cell_attr_graph(
        graph, has_changed_node_attr_to_cell_attr
    )

    ret = Data(
        x=node_attr,
        edge_index=edge_index,
        edge_attr=edge_attr,
        face=face,
        mask_cell_interior=mask_cell_interior,
    )

    ret.global_attr = global_attr

    return ret


def shuffle_np(array):
    array_t = array.copy()
    np.random.shuffle(array_t)
    return array_t









def export_uvp_to_tecplot(mesh, uvp_err, datalocation="node", file_name=None, physical_time=None, time_step=None,
                state_save_dir=None, device=None, plot_count=None,to_export = True):
        """
        导出uvp(node)数据到Tecplot DAT文件
        """
        case_name = mesh["case_name"]
        dt = mesh["dt"].squeeze().item()
        source = mesh["source"].squeeze().item()
        aoa = mesh["aoa"].squeeze().item()
        to_numpy = lambda x: x.cpu().numpy() if x.is_cuda else x.numpy()
        write_dataset = []
        interior_zone_numpy = {}
   

        for k, v in mesh.items():
            if isinstance(v, torch.Tensor):
                interior_zone_numpy[k] = to_numpy(v)
            else:
                interior_zone_numpy[k] = v   
        uv_uns = uvp_err[:,0:2].unsqueeze(0).float()
        p_uns = uvp_err[:,2:3].unsqueeze(0).float()
        if uvp_err.shape[1] > 3:
            uv_err = uvp_err[:,3:4].unsqueeze(0).float()
            interior_zone_numpy["uv_error"] = uv_err.numpy()
        if uvp_err.shape[1] > 4:
            p_err = uvp_err[:,4:5].unsqueeze(0).float()
            interior_zone_numpy["p_error"] = p_err.numpy()
        interior_zone_numpy["velocity"] = uv_uns.numpy()
        interior_zone_numpy["pressure"] = p_uns.numpy()
        
        interior_zone_numpy["mesh_pos"] = mesh["mesh_pos_unique"].unsqueeze(0).float().numpy()
        interior_zone_numpy['cells'] = mesh['cells_node_unique']
        interior_zone_numpy['cells_index'] = mesh['cells_index']
        interior_zone_numpy['face_node'] = mesh["edge_index_unique"]  
        interior_zone_numpy['zonename'] = 'Fluid'
        interior_zone_numpy["data_packing_type"] = ["node"]
        write_dataset.append(interior_zone_numpy)              


        try:
            Re=mesh["Re"].squeeze().item()
        except:
            Re=0
            Warning("No Re number in the mesh set to 0")
        
        # If Re is 0, try to compute it from rho, mean_u, and L
        if Re == 0:
            try:
                mean_u = mesh.get("mean_u", 1.0)
                if isinstance(mean_u, torch.Tensor):
                    mean_u = mean_u.item()
                L = mesh.get("L", 1.0)
                if isinstance(L, torch.Tensor):
                    L = L.item()
                mu_val = mesh.get("mu", 1.0)
                if isinstance(mu_val, torch.Tensor):
                    mu_val = mu_val.item()
                rho_val = mesh.get("rho", 1.0)
                if isinstance(rho_val, torch.Tensor):
                    rho_val = rho_val.item()
                
                if mu_val != 0:
                    Re = (rho_val * mean_u * L) / mu_val
            except:
                Re = 0

        if file_name is None:
            # 使用物理时间命名，类似OpenFOAM的时间目录风格
            if physical_time is not None:
                # 创建以物理时间命名的目录 (类似OpenFOAM的 0/, 0.01/, 0.02/ 等)
                time_dir = f"{state_save_dir}/t_{physical_time:.4f}s"
                os.makedirs(time_dir, exist_ok=True)
                saving_path = f"{time_dir}/t_{physical_time:.4f}s_{case_name}_Re={Re:.2f}_aoa={aoa:.2f}.dat"
            elif time_step is not None:
                # 使用时间步索引
                saving_dir = f"{state_save_dir}/step_{time_step:04d}"
                os.makedirs(saving_dir, exist_ok=True)
                saving_path = f"{saving_dir}/{case_name}_Re={Re:.2f}_dt={dt:.3f}_source={source:.2f}_aoa={aoa:.2f}.dat"
            else:
                # Default case: use state_save_dir if available, otherwise use current directory
                if state_save_dir is not None:
                    os.makedirs(state_save_dir, exist_ok=True)
                    saving_path = f"{state_save_dir}/{case_name}_Re={Re:.2f}_aoa={aoa:.2f}.dat"
                else:
                    saving_path = f"{case_name}_Re={Re:.2f}_aoa={aoa:.2f}.dat"
        else:
            saving_path = file_name

        if to_export:
            write_uvp_tecplotzone(
                filename=saving_path,
                datasets=write_dataset,
                time_step_length=1,
            )
        
     

id1_kenerl = torch.Tensor([[1, 0],[0, 0]]).unsqueeze(0).unsqueeze(0)
def get_id1(id):
    return F.conv2d(torch.from_numpy(id).unsqueeze(0).unsqueeze(0).float(), id1_kenerl, padding=(0, 0)).long().reshape(-1).numpy()

id2_kenerl = torch.Tensor([[0, 1],[0, 0]]).unsqueeze(0).unsqueeze(0)
def get_id2(id):
    return F.conv2d(torch.from_numpy(id).unsqueeze(0).unsqueeze(0).float(), id2_kenerl, padding=(0, 0)).long().reshape(-1).numpy()

id3_kenerl = torch.Tensor([[0, 0],[0, 1]]).unsqueeze(0).unsqueeze(0)
def get_id3(id):
    return F.conv2d(torch.from_numpy(id).unsqueeze(0).unsqueeze(0).float(), id3_kenerl, padding=(0, 0)).long().reshape(-1).numpy()

id4_kenerl = torch.Tensor([[0, 0],[1, 0]]).unsqueeze(0).unsqueeze(0)
def get_id4(id):
    return F.conv2d(torch.from_numpy(id).unsqueeze(0).unsqueeze(0).float(), id4_kenerl, padding=(0, 0)).long().reshape(-1).numpy()

n_kernel =torch.Tensor([[0, 1,0],[0, 0,0],[0, 0,0]]).unsqueeze(0).unsqueeze(0)
def find_north(v):
    if isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), n_kernel, padding=(0, 0)).long().reshape(-1).numpy()
    elif isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), n_kernel.cuda(), padding=(0, 0)).long().reshape(-1)

s_kernel = torch.Tensor([[0, 0,0],[0, 0,0],[0, 1,0]]).unsqueeze(0).unsqueeze(0)
def find_south(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), s_kernel.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), s_kernel, padding=(0, 0)).long().reshape(-1).numpy()

w_kernel = torch.Tensor([[0, 0,0],[1, 0,0],[0, 0,0]]).unsqueeze(0).unsqueeze(0)
def find_west(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), w_kernel.cuda(), padding=(0, 0)).long().reshape(-1)
    
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), w_kernel, padding=(0, 0)).long().reshape(-1).numpy()

e_kernel = torch.Tensor([[0, 0,0],[0, 0,1],[0, 0,0]]).unsqueeze(0).unsqueeze(0)

def find_east(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), e_kernel.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray): 
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), e_kernel, padding=(0, 0)).long().reshape(-1).numpy()

mid_kernel = torch.Tensor([[0, 0,0],[0, 1,0],[0, 0,0]]).unsqueeze(0).unsqueeze(0)
def find_mid(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), mid_kernel.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), mid_kernel, padding=(0, 0)).long().reshape(-1).numpy()

left_kernel = torch.Tensor([1, 0]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def get_left(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), left_kernel, padding=(0, 0)).long().reshape(-1).numpy()

right_kernel = torch.Tensor([0, 1]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def get_right(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), right_kernel, padding=(0, 0)).long().reshape(-1).numpy()

up_kernel = torch.Tensor([1, 0]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def get_up(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), up_kernel, padding=(0, 0)).long().reshape(-1).numpy()

down_kernel = torch.Tensor([0, 1]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def get_down(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), down_kernel, padding=(0, 0)).long().reshape(-1).numpy()


left_kernel_node = torch.Tensor([1, 0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def get_left_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), left_kernel_node, padding=(0, 0)).long().reshape(-1).numpy()

right_kernel_node = torch.Tensor([0,0, 1]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def get_right_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), right_kernel_node, padding=(0, 0)).long().reshape(-1).numpy()

up_kernel_node = torch.Tensor([1, 0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def get_up_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), up_kernel_node, padding=(0, 0)).long().reshape(-1).numpy()

down_kernel_node= torch.Tensor([0,0, 1]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def get_down_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), down_kernel_node, padding=(0, 0)).long().reshape(-1).numpy()

kernel_1 = torch.Tensor([[1, 0,0],[0, 0,0],[0, 0,0]]).unsqueeze(0).unsqueeze(0)
def node_1(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), kernel_1.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kernel_1, padding=(0, 0)).long().reshape(-1).numpy()

kernel_3 = torch.Tensor([[0, 0,1],[0, 0,0],[0, 0,0]]).unsqueeze(0).unsqueeze(0)
def node_3(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), kernel_3.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kernel_3, padding=(0, 0)).long().reshape(-1).numpy()

kernel_7 = torch.Tensor([[0, 0,0],[0, 0,0],[1, 0,0]]).unsqueeze(0).unsqueeze(0)
def node_7(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), kernel_7.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kernel_7, padding=(0, 0)).long().reshape(-1).numpy()

kernel_9 = torch.Tensor([[0, 0,0],[0, 0,0],[0, 0,1]]).unsqueeze(0).unsqueeze(0)
def node_9(v):
    if isinstance(v, torch.Tensor):
        return F.conv2d(v.unsqueeze(0).unsqueeze(0).float(), kernel_9.cuda(), padding=(0, 0)).long().reshape(-1)
    elif isinstance(v, np.ndarray):
        return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kernel_9, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_ww = torch.Tensor([1, 0,0,0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def ww_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_ww, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_w = torch.Tensor([0, 1,0,0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def w_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_w, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_ee = torch.Tensor([0, 0,0,0,1]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def ee_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_ee, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_e = torch.Tensor([0, 0,0,1,0]).unsqueeze(0).unsqueeze(1).unsqueeze(2)
def e_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_e, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_nn = torch.Tensor([1, 0,0,0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def nn_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_nn, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_n = torch.Tensor([0, 1,0,0,0]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def n_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_n, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_ss = torch.Tensor([0, 0,0,0,1]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def ss_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_ss, padding=(0, 0)).long().reshape(-1).numpy()

kenerl_s = torch.Tensor([0, 0,0,1,0]).unsqueeze(0).unsqueeze(1).unsqueeze(3)
def s_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), kenerl_s, padding=(0, 0)).long().reshape(-1).numpy()


find_kenerl_ww = torch.Tensor([[0, 0,0,0,0],[0, 0,0,0,0],[1, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,0]]).unsqueeze(0).unsqueeze(0)
def find_ww_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), find_kenerl_ww, padding=(0, 0)).long().reshape(-1).numpy()

find_kenerl_ee = torch.Tensor([[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,1],[0, 0,0,0,0],[0, 0,0,0,0]]).unsqueeze(0).unsqueeze(0)
def find_ee_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), find_kenerl_ee, padding=(0, 0)).long().reshape(-1).numpy()

find_kenerl_nn = torch.Tensor([[0, 0,1,0,0],[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,0]]).unsqueeze(0).unsqueeze(0)
def find_nn_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), find_kenerl_nn, padding=(0, 0)).long().reshape(-1).numpy()

find_kenerl_ss = torch.Tensor([[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,1,0,0]]).unsqueeze(0).unsqueeze(0)
def find_ss_node(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), find_kenerl_ss, padding=(0, 0)).long().reshape(-1).numpy()


find_kenerl_mid_quick = torch.Tensor([[0, 0,0,0,0],[0, 0,0,0,0],[0, 0,1,0,0],[0, 0,0,0,0],[0, 0,0,0,0]]).unsqueeze(0).unsqueeze(0)
def find_mid_quick(v):
    return F.conv2d(torch.from_numpy(v).unsqueeze(0).unsqueeze(0).float(), find_kenerl_mid_quick, padding=(0, 0)).long().reshape(-1).numpy()