import sys
import os
cur_path = os.path.split(__file__)[0]
sys.path.append(cur_path)
import torch
import numpy as np
from models.NNsolver import NNSolver
from torch.optim import Adam
from utils import get_param
import time
from utils.get_param import get_hyperparam
from utils.Logger import Logger
from torch_geometric.nn import global_add_pool,global_mean_pool
from torch_geometric.data.batch import Batch
from dataset import Graph_loader
from utils.SOAPopt import SOAP
from math import ceil
import random
import datetime
import subprocess



torch.set_float32_matmul_precision('high')


# configurate parameters
params = get_param.params()
seed = int(datetime.datetime.now().timestamp())
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.set_per_process_memory_fraction(0.99, params.on_gpu)
torch.set_num_threads(os.cpu_count() // 2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger = Logger(
    get_hyperparam(params),
    use_dat=True,
    params=params,
    copy_code=True,
)


# initialize Training Dataset
start = time.time()
datasets_factory = Graph_loader.DatasetFactory(
    params=params,
    dataset_dir=params.dataset_dir,
    state_save_dir=logger.saving_path,
    device=device,
)

# refresh dataset size
params.dataset_size = datasets_factory.dataset_size

# create dataset objetc
datasets, loader, sampler = datasets_factory.create_datasets(
    batch_size=params.batch_size, num_workers=0, pin_memory=False
)
mesh = datasets.meta_pool[0] 
end = time.time()
print("Training traj has been loaded time consuming:{0}".format(end - start))

# initialize fluid model

model = NNSolver(
    message_passing_num=params.message_passing_num,
    node_input_size=params.node_input_size,
    edge_input_size=params.edge_input_size,
    node_output_size=params.node_output_size,
    hidden_size=params.hidden_size,
    params = params,
    device=device)

model.train()

#optimizer = Adam(model.parameters(), lr=params.lr)
#SOAP is preferred for training 

optimizer = SOAP(
                model.parameters(),
                lr=params.lr,
                betas=(0.95, 0.95),
                weight_decay=0.01 ,
                precondition_frequency=10 ,
                max_precond_dim=10000,
                precondition_1d=False,
                normalize_grads=False,
                eps=1e-8 ,
                correct_bias=True,
            )

if params.use_lr_sche:

    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, 
                max_lr=params.lr,
                total_steps=params.n_epochs,
                pct_start=0.3, 
                anneal_strategy='linear', 

            )

else:
    lr_scheduler = None

if (
    params.load_latest
    or params.load_date_time is not None
    or params.load_index is not None
):
    logger.load_logger(datetime=params.load_date_time)

    if params.load_optimizer:
        params.load_date_time, params.load_index = logger.load_state(
            model=model,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            datetime=params.load_date_time,
            index=params.load_index,
            device=device,
        )
    else:
        params.load_date_time, params.load_index = logger.load_state(
            model=model,
            optimizer=None,
            scheduler=lr_scheduler,
            datetime=params.load_date_time,
            index=params.load_index,
            device=device,
        )
    params.load_index = int(params.load_index)
    optimizer.param_groups[0]["lr"] = params.lr
    print(f"loaded: {params.load_date_time}, {params.load_index}")
params.load_index = 0 if params.load_index is None else params.load_index


load_index = params.load_index
n_epochs = params.n_epochs

max_inner_steps = params.max_inner_steps

# training loop
train_steps=0
current_time=0.0

for epoch in range(n_epochs):

    payback = False

    if epoch % ceil(params.average_sequence_length / (params.dataset_size)) == 0:
        rst_time = ceil(params.dataset_size / (params.average_sequence_length))
        # rst_time = 1
        datasets._set_reset_env_flag(flag=True, rst_time=rst_time)
    start = time.time()


    for i_iter in range(params.max_inner_steps):
        train_steps+=1
        sampler.set_epoch(train_steps)
        
        if i_iter == params.max_inner_steps - 1:
            payback=True


        for batch_index, (graph_node,graph_extended_edge_xi,graph_extended_edge_eta,graph_extended_cell,graph_extended_node,graph_Index)in enumerate(loader):
     

            graph_node.x = datasets.uvp_node_pool[graph_node.global_idx].to(device)
            graph_node = graph_node.to(device)
            graph_extended_edge_xi = graph_extended_edge_xi.to(device)
            graph_extended_edge_eta = graph_extended_edge_eta.to(device)
            graph_extended_cell = graph_extended_cell.to(device)
            graph_extended_node = graph_extended_node.to(device)
            graph_Index = graph_Index.to(device)
        
            optimizer.zero_grad()
            
            graph_node = datasets.datapreprocessing(graph_node,graph_Index)


            loss_cont,loss_mom_x,loss_mom_y,uvp_new = model(graph_node, graph_extended_edge_xi,
                                                                                graph_extended_edge_eta,
                                                                                graph_extended_cell,
                                                                                graph_extended_node,
                                                                                graph_Index)
       
            loss_cont = global_mean_pool(loss_cont**2,batch = graph_node.batch).view(-1)

            loss_mom = global_mean_pool(loss_mom_x**2,batch = graph_node.batch).view(-1)+global_mean_pool(loss_mom_y**2,batch = graph_node.batch).view(-1) 
            loss_batch = (     
                + 10* loss_cont
                + 1 * (loss_mom_x + loss_mom_y)   
            )
            # loss_cont = torch.sqrt(global_add_pool(loss_cont**2, batch=graph_node.batch).view(-1))
            # loss_mom_x = torch.sqrt(global_add_pool(loss_momentum_x**2, batch=graph_node.batch).view(-1))
            # loss_mom_y = torch.sqrt(global_add_pool(loss_momentum_y**2, batch=graph_node.batch).view(-1))

            # loss_batch = (     
            #     + 6e4* loss_cont
            #     + 5e4 * (loss_mom_x + loss_mom_y)   
            # )
            loss = torch.mean(torch.log(loss_batch))
            loss.backward() 
            optimizer.step()
            # perform optimization step
            learning_rate = optimizer.state_dict()["param_groups"][0]["lr"]
            current_time = epoch + 1
            global_idx = graph_node.global_idx.cpu()
            if payback:
                global_idx = graph_node.global_idx.cpu()
                datasets.payback(
                    uvp_new.clone().cpu(),
                    graph_node,
                    global_idx,
                    physical_time=current_time,
                    time_step=epoch
                )
    graph_node_list = Batch.to_data_list(graph_node)
    # 输出此epoch的处理时间
    print(f"Epoch {epoch} completed in {time.time() - start:.2f} seconds")
    if params.use_lr_sche:
        lr_scheduler.step()
    if (epoch+1) % 1 == 0:
 
        learning_rate = optimizer.state_dict()["param_groups"][0]["lr"]
        logger.log_items(
            epoch,
            loss=loss.item(),
            loss_cont = loss_cont.mean().cpu().item(),
            loss_mom = loss_mom.mean().cpu().item(),
            lr=learning_rate,
            epoch_time=time.time() - start
            )
    if (epoch % 20== 0 and params.log) or (epoch == n_epochs - 1):
        model_saving_path = logger.save_state(
            model=model,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            index=epoch,loss=loss.mean()
        )
