import torch.nn as nn
import torch

from .GNNblocks import EdgeBlock, NodeBlock
from utils.utilities import (
    decompose_and_trans_node_attr_to_cell_attr_graph,
    copy_geometric_data,

)
from torch_geometric.data import Data




def build_mlp(
    in_size, hidden_size, out_size, drop_out=True, lay_norm=True, dropout_prob=0.2
):
    if drop_out:
        module = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Dropout(p=dropout_prob),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=dropout_prob),
            nn.GELU(),
            nn.Linear(hidden_size, out_size),
        )
    else:
        module = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, out_size),
        )
    if lay_norm:
        return nn.Sequential(module, nn.LayerNorm(normalized_shape=out_size))
    return module


def build_mlp_test(
    in_size,
    hidden_size,
    out_size,
    drop_out=False,
    lay_norm=True,
    dropout_prob=0.2,
    specify_hidden_layer_num=2,
):
    layers = []
    layers.append(nn.Linear(in_size, hidden_size))
    if drop_out:
        layers.append(nn.Dropout(p=dropout_prob))
    layers.append(nn.GELU())

    # Add specified number of hidden layers
    for i in range(specify_hidden_layer_num - 1):
        layers.append(nn.Linear(hidden_size, hidden_size))
        if drop_out:
            layers.append(nn.Dropout(p=dropout_prob))
        layers.append(nn.GELU())

    layers.append(nn.Linear(hidden_size, out_size))

    if lay_norm:
        layers.append(nn.LayerNorm(normalized_shape=out_size))

    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(
        self,
        node_input_size=128,
        edge_input_size=128,
  
        hidden_size=128,
 
    ):
        super(Encoder, self).__init__()

        self.eb_encoder = build_mlp(edge_input_size, hidden_size, int(hidden_size/2), drop_out=False)
        self.nb_encoder = build_mlp(node_input_size, hidden_size, int(hidden_size), drop_out=False)



    def forward(self, graph_node):
        (
            node_attr,
            edge_index,
            edge_attr,
            face,
            _,
            _,
        ) = decompose_and_trans_node_attr_to_cell_attr_graph(
            graph_node, has_changed_node_attr_to_cell_attr=False
        )

        # cell_ = self.cb_encoder(cell_attr)*mask_cell_interior.view(-1,1).long()
        node_ = self.nb_encoder(node_attr)
        edge_ = self.eb_encoder(edge_attr)
        uni_edge = torch.cat(torch.chunk(edge_,2,dim=0),dim=-1)

        return Data(x=node_, edge_attr=uni_edge, edge_index=edge_index, face=face)
         
        


class GnBlock(nn.Module):
    def __init__(self, hidden_size=128):
        super(GnBlock, self).__init__()

        eb_input_dim = int(3 * (hidden_size))
        nb_input_dim = int(hidden_size + (hidden_size / 2.0))

        nb_custom_func = build_mlp(
            nb_input_dim, hidden_size, int(hidden_size), drop_out=False
        )
        self.nb_module = NodeBlock(
   
            custom_func=nb_custom_func,
        )
        eb_custom_func = build_mlp(
            eb_input_dim, hidden_size, int(hidden_size), drop_out=False
        )
        self.eb_module = EdgeBlock(custom_func=eb_custom_func)

    def forward(self, graph_node):
        graph_node_last = copy_geometric_data(
            graph_node, has_changed_node_attr_to_cell_attr=True
        )
 

        graph_node = self.eb_module(graph_node)

        graph_node = self.nb_module(graph_node)

        # resdiual connection
        x = graph_node.x + graph_node_last.x
        edge_attr = graph_node.edge_attr + graph_node_last.edge_attr

        return Data(
            x=x,
            edge_attr=edge_attr,
            edge_index=graph_node.edge_index,
            face=graph_node.face,
        )


class Decoder(nn.Module):
    def __init__(
        self,
        hidden_size=128,
 

        node_output_size=3,

    ):
        super(Decoder, self).__init__()


        self.node_decode_module = build_mlp_test(
            1 * int((hidden_size)),
            hidden_size,
            node_output_size,
            drop_out=False,
            lay_norm=False,
            specify_hidden_layer_num=2,
        )

    def forward(self,latent_graph_node=None):
        node_attr, _, _, _, _, _ = decompose_and_trans_node_attr_to_cell_attr_graph(
            latent_graph_node, has_changed_node_attr_to_cell_attr=True
        )

        node_decode_attr = self.node_decode_module(node_attr)
        
        return node_decode_attr


    
class EncoderProcesser(nn.Module):

    def __init__(self, message_passing_num, edge_input_size,node_input_size,hidden_size=128):

        super(EncoderProcesser, self).__init__()

        self.encoder = Encoder(node_input_size=node_input_size,edge_input_size=edge_input_size, hidden_size=hidden_size)
        self.message_passing_num = message_passing_num
        processer_list = []
        for _ in range(message_passing_num):
            processer_list.append(GnBlock(hidden_size=hidden_size))
        self.processer_list = nn.ModuleList(processer_list)
        
       
        

        
    def forward(self, graph_node):

        latent_graph_node= self.encoder(graph_node)

        for model in self.processer_list:
            latent_graph_node = model(latent_graph_node)

 
      
        return latent_graph_node.x




class EncoderProcesserDecoder(nn.Module):

    def __init__(self, message_passing_num, edge_input_size,node_input_size,node_output_size,hidden_size=128):

        super(EncoderProcesserDecoder, self).__init__()

        self.encoder = Encoder(node_input_size=node_input_size,edge_input_size=edge_input_size, hidden_size=hidden_size)
        self.message_passing_num = message_passing_num
        processer_list = []
        for _ in range(message_passing_num):
            processer_list.append(GnBlock(hidden_size=hidden_size))
        self.processer_list = nn.ModuleList(processer_list)
        
        self.decoder = Decoder(hidden_size=hidden_size,node_output_size=node_output_size)
        

        
    def forward(self, graph_node):

        latent_graph_node = self.encoder(graph_node)
        # graph_embeded = copy_geometric_data(latent_graph_cell,has_changed_node_attr_to_cell_attr=True)
        # count = self.message_passing_num
        for model in self.processer_list:
            latent_graph_node = model(latent_graph_node)

    
        node_decode_attr = self.decoder(latent_graph_node)

      
        return node_decode_attr
    




