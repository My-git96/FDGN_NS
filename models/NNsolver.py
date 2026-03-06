import sys
import os

dirname = os.path.dirname(__file__)
sys.path.append(dirname)
from .GNNmodel import EncoderProcesserDecoder
import torch.nn as nn
import torch
from torch_scatter import scatter
from torch_geometric.data.batch import Batch
from utils.utilities import NodeType
from models.Numericalmodel import FD_discretizer



class NNSolver(nn.Module):
    def __init__(
        self,
        message_passing_num,
        node_input_size,
        edge_input_size,
        node_output_size,
        hidden_size,
        device,
        params,
        model_dir=None,
    ) -> None:
        super(NNSolver, self).__init__()
        self._device = device
    
        self.params = params
        self.model_dir = model_dir

        self.gn= EncoderProcesserDecoder(
            message_passing_num=message_passing_num,

            edge_input_size=edge_input_size,
            node_input_size=node_input_size,
            node_output_size = node_output_size,
    

            hidden_size=hidden_size,
        ).to(device)

        self.FD_discretize = FD_discretizer()


    
        print("Solver model initialized")

    def forward(self,graph_node, graph_edge_xi=None,
        graph_edge_eta=None,
        graph_block_cell=None,
        graph_extended=None,
        graph_Index=None,):



        batch_node_list = Batch.to_data_list(graph_node)
    
        edge_batch = []

        # loss_mom = loss_momtentum_x+loss_momtentum_y
        for i,g in enumerate(batch_node_list):
    
            count = g.edge_index.shape[1]*2
            edge_batch.append(torch.full((count,),i))

        edge_batch = torch.cat(edge_batch).cuda()

    

        norm_edge = self.normalize_graph_features(graph_node.edge_attr,edge_batch)
        uv_old = (graph_node.x[:,0:2].clone())/graph_Index.uvp_dim[graph_node.batch,0:2]
        norm_node = self.normalize_graph_features(graph_node.x,graph_node.batch)

        types = graph_node.node_type.clone().view(-1).to(torch.long)

        one_hot_feature = torch.nn.functional.one_hot(types, max(node.value for node in NodeType)+1)



        graph_node.edge_attr = norm_edge

        graph_node.x = torch.cat((norm_node,one_hot_feature),dim=-1)

        predicted_node_uvp_ = self.gn(graph_node)
        node_decode_uv,node_decode_p = 10*torch.tanh((predicted_node_uvp_[:,0:2])/10), 10*torch.tanh((predicted_node_uvp_[:,2:3])/10)

        predicted_node_uvp = torch.cat((node_decode_uv.clone(),node_decode_p.clone()),dim=1)
 
        uv_old = (graph_node.x[:,0:2].clone())/graph_Index.uvp_dim[graph_node.batch,0:2]
        loss_cont,loss_momtentum_x,loss_momtentum_y= self.FD_discretize(
            original_uv=predicted_node_uvp, uv_old=uv_old,
            graph_node=graph_node, graph_edge_xi=graph_edge_xi,
            graph_edge_eta=graph_edge_eta, graph_block_cell=graph_block_cell,
            graph_extended=graph_extended, graph_Index=graph_Index,
       
        )

        dim_predicted_uvp_node = (
             predicted_node_uvp.clone() * graph_Index.uvp_dim[graph_node.batch]
        )
        return loss_cont,loss_momtentum_x,loss_momtentum_y,dim_predicted_uvp_node

        

      
        









    








        
        
        
        
        
        
        



        

    def normalize_graph_features(self,x, batch):
        
        mean = scatter(x, batch, dim=0, reduce="mean")
        residual = x - mean[batch]
        var = scatter(residual**2, batch, dim=0, reduce="mean")
        std = torch.sqrt(var)
        x = residual / (std[batch] + 1e-8)

        return x



    def load_checkpoint(
        self, optimizer=None, scheduler=None, ckpdir=None, device=None, is_training=True
    ):
        if ckpdir is None:
            ckpdir = self.model_dir
        dicts = torch.load(ckpdir, map_location=device,weights_only=False)
        self.load_state_dict(dicts["model"])
        keys = list(dicts.keys())
        keys.remove("model")
        if optimizer is not None:
            if type(optimizer) is not list:
                optimizer = [optimizer]
            for i, o in enumerate(optimizer):
                o.load_state_dict(dicts["optimizer{}".format(i)])
                keys.remove("optimizer{}".format(i))

        if scheduler is not None:
            if type(scheduler) is not list:
                scheduler = [scheduler]
            for i, s in enumerate(scheduler):
                s.load_state_dict(dicts["scheduler{}".format(i)])
                keys.remove("scheduler{}".format(i))

        if not is_training:
            for key in keys.copy():
                if key.find("optimizer") >= 0:
                    keys.remove(key)
                elif key.find("scheduler") >= 0:
                    keys.remove(key)

        print("Simulator model and optimizer/scheduler loaded checkpoint %s" % ckpdir)

    def save_checkpoint(self, path=None, optimizer=None, scheduler=None):
        if path is None:
            path = self.model_dir

        model = self.state_dict()

        to_save = {"model": model}

        if type(optimizer) is not list:
            optimizer = [optimizer]
        for i, o in enumerate(optimizer):
            to_save.update({"optimizer{}".format(i): o.state_dict()})

        if scheduler is not None:
            if type(scheduler) is not list:
                scheduler = [scheduler]
            for i, s in enumerate(scheduler):
                # to_save.update({"scheduler{}".format(i): s.get_variable()})
                to_save.update({"scheduler{}".format(i): s.state_dict()})
            
        torch.save(to_save, path)
        print("Solver model saved at %s" % path)