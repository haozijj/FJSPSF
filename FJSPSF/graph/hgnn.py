import torch
from torch import nn
from torch.nn import Identity
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv # Ensure PyTorch Geometric is installed

class GATedge(nn.Module):
    '''
    Machine node embedding
    '''
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_head,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None):
        '''
        :param in_feats: tuple, input dimension of (operation node, machine node)
        :param out_feats: Dimension of the output (machine embedding)
        :param num_head: Number of heads
        '''
        super(GATedge, self).__init__()
        self._num_heads = num_head  # single head is used in the actual experiment
        self._in_src_feats = in_feats[0]
        self._in_dst_feats = in_feats[1]
        self._out_feats = out_feats

        if isinstance(in_feats, tuple):
            self.fc_src = nn.Linear(
                self._in_src_feats, out_feats * num_head, bias=False)
            self.fc_dst = nn.Linear(
                self._in_dst_feats, out_feats * num_head, bias=False)
            self.fc_edge = nn.Linear(
                1, out_feats * num_head, bias=False)
        else:
            self.fc = nn.Linear(
                self._in_src_feats, out_feats * num_head, bias=False)
        self.attn_l = nn.Parameter(torch.rand(size=(1, num_head, out_feats), dtype=torch.float))
        self.attn_r = nn.Parameter(torch.rand(size=(1, num_head, out_feats), dtype=torch.float))
        self.attn_e = nn.Parameter(torch.rand(size=(1, num_head, out_feats), dtype=torch.float))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        # Deprecated in final experiment
        if residual:
            if self._in_dst_feats != out_feats:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, num_head * out_feats, bias=False)
            else:
                self.res_fc = Identity()
        else:
            self.register_buffer('res_fc', None)
        self.reset_parameters()
        self.activation = activation

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        if hasattr(self, 'fc'):
            nn.init.xavier_normal_(self.fc.weight, gain=gain)
        else:
            nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        nn.init.xavier_normal_(self.attn_e, gain=gain)

    def forward(self, ope_ma_adj_batch, batch_idxes, feat):
        # Two linear transformations are used for the machine nodes and operation nodes, respective
        # In linear transformation, an W^O (\in R^{d \times 7}) for \mu_{ijk} is equivalent to
        #   W^{O'} (\in R^{d \times 6}) and W^E (\in R^{d \times 1}) for the nodes and edges respectively
        if isinstance(feat, tuple):
            h_src = self.feat_drop(feat[0])
            h_dst = self.feat_drop(feat[1])
            if not hasattr(self, 'fc_src'):
                self.fc_src, self.fc_dst = self.fc, self.fc
            feat_src = self.fc_src(h_src)
            feat_dst = self.fc_dst(h_dst)
        else:
            # Deprecated in final experiment
            h_src = h_dst = self.feat_drop(feat)
            feat_src = feat_dst = self.fc(h_src).view(
                -1, self._num_heads, self._out_feats)
        feat_edge = self.fc_edge(feat[2].unsqueeze(-1))

        # feat_src = feat_src.view(-1, self._num_heads, self._out_feats)
        # feat_dst = feat_dst.view(-1, self._num_heads, self._out_feats)
        # feat_edge = feat_edge.view(-1, self._num_heads, self._out_feats)
        # Calculate attention coefficients
        el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)
        ee = (feat_edge * self.attn_l).sum(dim=-1).unsqueeze(-1)
        el_add_ee = ope_ma_adj_batch[batch_idxes].unsqueeze(-1) * el.unsqueeze(-2) + ee
        a = el_add_ee + ope_ma_adj_batch[batch_idxes].unsqueeze(-1) * er.unsqueeze(-3)
        eijk = self.leaky_relu(a)
        ekk = self.leaky_relu(er + er)

        # Normalize attention coefficients
        mask = torch.cat((ope_ma_adj_batch[batch_idxes].unsqueeze(-1)==1,
                          torch.full(size=(ope_ma_adj_batch[batch_idxes].size(0), 1,
                                           ope_ma_adj_batch[batch_idxes].size(2), 1),
                                     dtype=torch.bool, fill_value=True)), dim=-3)
        e = torch.cat((eijk, ekk.unsqueeze(-3)), dim=-3)
        e[~mask] = float('-inf')
        alpha = F.softmax(e.squeeze(-1), dim=-2)
        alpha_ijk = alpha[..., :-1, :]
        alpha_kk = alpha[..., -1, :].unsqueeze(-2)

        # Calculate an return machine embedding
        Wmu_ijk = feat_edge + feat_src.unsqueeze(-2)
        a = Wmu_ijk * alpha_ijk.unsqueeze(-1)
        b = torch.sum(a, dim=-3)
        c = feat_dst * alpha_kk.squeeze().unsqueeze(-1)
        nu_k_prime = torch.sigmoid(b+c)
        return nu_k_prime

class MLPsim(nn.Module):
    '''
    Part of operation node embedding
    '''
    def __init__(self,
                 in_feats,
                 out_feats,
                 hidden_dim,
                 num_head,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False):
        '''
        :param in_feats: Dimension of the input vectors of the MLPs
        :param out_feats: Dimension of the output (operation embedding) of the MLPs
        :param hidden_dim: Hidden dimensions of the MLPs
        :param num_head: Number of heads
        '''
        super(MLPsim, self).__init__()
        self._num_heads = num_head
        self._in_feats = in_feats
        self._out_feats = out_feats

        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.project = nn.Sequential(
            nn.Linear(self._in_feats, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, self._out_feats),
        )

        # Deprecated in final experiment
        if residual:
            if self._in_dst_feats != out_feats:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, self._num_heads * out_feats, bias=False)
            else:
                self.res_fc = Identity()
        else:
            self.register_buffer('res_fc', None)

    def forward(self, feat, adj):
        # MLP_{\theta_x}, where x = 1, 2, 3, 4
        # Note that message-passing should along the edge (according to the adjacency matrix)
        a = adj.unsqueeze(-1) * feat.unsqueeze(-3)
        b = torch.sum(a, dim=-2)
        c = self.project(b)
        return c






class HeteroGAT_for_OpeNodes(nn.Module):
    """
    A heterogeneous graph attention network specifically designed for operation nodes in DAG-FJSP.
    It aggregates information from predecessors, successors, and optional machines to update operation node embeddings.
    """
    def __init__(self,
                 ope_in_dim,      # Initial feature dimension of operation nodes
                 ma_in_dim,       # Initial feature dimension of machine nodes
                 hidden_dim,      # Hidden dimension of GNN middle layers
                 out_dim,         # Final output dimension of operation node embeddings
                 num_heads=4,     # Number of attention heads
                 dropout=0.1):    # Dropout ratio
        """
        :param ope_in_dim: Dimension of the raw feature vector of operation nodes
        :param ma_in_dim: Dimension of the raw feature vector of machine nodes
        :param hidden_dim: Hidden dimension of GNN layers
        :param out_dim: Final dimension of operation node embeddings
        :param num_heads: Number of attention heads
        :param dropout: Dropout ratio
        """
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        
        # 1. Initial feature projection
        # Project node features of different types into the same hidden dimension
        self.ope_proj = nn.Linear(ope_in_dim, hidden_dim)
        self.ma_proj = nn.Linear(ma_in_dim, hidden_dim)

        # 2. Define heterogeneous GNN layers
        # HeteroConv allows specifying different GNN layers for each edge type
        # GATConv's (-1, -1) means automatic inference of source and target node input dimensions
        # add_self_loops=False because we will manually combine self-information after aggregation
        # The output dimension of GATConv is hidden_dim * num_heads (since multi-head outputs are concatenated)
        # Therefore, subsequent processing needs to take this into account
        
        # Define relation 1: operation -> predecessor operation ('ope' processes its 'precedes' neighbor 'ope')
        gat_precedes = GATConv((-1, -1), hidden_dim, heads=num_heads, dropout=dropout, add_self_loops=False)
        # Define relation 2: operation -> successor operation ('ope' processes its 'succeeds' neighbor 'ope')
        gat_succeeds = GATConv((-1, -1), hidden_dim, heads=num_heads, dropout=dropout, add_self_loops=False)
        # Define relation 3: machine -> processable operation ('ope' processes its 'processed_by' neighbor 'ma')
        # Note: Here we assume information flows from machine to operation, so source is 'ma' and target is 'ope'
        # If your edge definition is operation pointing to machine, you need to adjust the GATConv input order or edge direction
        gat_ma_to_ope = GATConv((-1, -1), hidden_dim, heads=num_heads, dropout=dropout, add_self_loops=False)

        self.conv1 = HeteroConv({
            ('ope', 'precedes', 'ope'): gat_precedes,
            ('ope', 'succeeds', 'ope'): gat_succeeds,
            ('ma', 'processed_by', 'ope'): gat_ma_to_ope, 
            # If you have other relations, such as operation to machine ('ope', 'processed_on', 'ma'), you can add them here
            # Note that the keys of HeteroConv's output dictionary are *target node types*
        }, aggr='sum') # 'sum' indicates how to aggregate messages from different relations (summation)
        
        # 3. Final output layer
        # Perform final transformation of aggregated information (including self-information) through an MLP
        # Input dimension is: self-projected features (hidden_dim) + aggregated neighbor features (hidden_dim * num_heads)
        self.final_mlp = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim * num_heads, hidden_dim), # Corrected input dimension
            nn.LeakyReLU(),
            nn.Dropout(p=dropout), # Dropout can also be added in the MLP
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x_dict, edge_index_dict):
        """
        :param x_dict: Dictionary containing node types and corresponding features
                      e.g., {'ope': ope_features, 'ma': ma_features}
        :param edge_index_dict: Dictionary containing edge types and corresponding adjacency relations
                               e.g., {('ope', 'precedes', 'ope'): edge_index_pre, ...}
        :return: Updated operation node embeddings
        """
        
        # Step A: Perform linear projection on raw features
        ope_feat_proj = F.leaky_relu(self.ope_proj(x_dict['ope']))
        ma_feat_proj = F.leaky_relu(self.ma_proj(x_dict['ma']))
        
        x_dict_proj = {
            'ope': ope_feat_proj,
            'ma': ma_feat_proj
        }

        # Step B: Pass messages through heterogeneous GNN layers
        # The output of conv1 is a dictionary, where keys are target node types and values are embeddings after aggregating all neighbor information
        aggregated_neighbors_dict = self.conv1(x_dict_proj, edge_index_dict)
        
        # Get aggregated neighbor information for operation nodes
        # If an operation does not have any neighbors of the specified type, HeteroConv may not include that node type key in the output dictionary
        # Or its corresponding aggregated features might be a zero vector, depending on the implementation and aggr settings
        if 'ope' in aggregated_neighbors_dict:
            ope_aggregated_neighbors = aggregated_neighbors_dict['ope']
        else:
            # If 'ope' is not the target node of any relation, or no edges point to it,
            # then aggregated_neighbors_dict['ope'] may not exist or be empty.
            # We need to create a zero tensor as a placeholder.
            # GATConv multi-head output dimension is hidden_dim * num_heads
            num_opes = x_dict['ope'].size(0)
            # Determine the output dimension of a GAT layer; all GAT layers should have consistent output dimensions (hidden_dim * num_heads)
            # Taking ('ope', 'precedes', 'ope') as an example
            example_gat_layer = self.conv1.convs[('ope', 'precedes', 'ope')]
            agg_feat_dim = example_gat_layer.out_channels * example_gat_layer.heads
            ope_aggregated_neighbors = torch.zeros(num_opes, agg_feat_dim).to(x_dict['ope'].device)

        # Step C: Combine self-information with aggregated neighbor information
        # Concatenate operation nodes' own projected features with aggregated neighbor features
        combined_ope_feat = torch.cat([ope_feat_proj, ope_aggregated_neighbors], dim=-1)

        # Step D: Get output through final MLP
        final_ope_embedding = self.final_mlp(combined_ope_feat)
        
        return final_ope_embedding

if __name__ == '__main__':
    # --- Usage Example ---
    print("PyTorch Geometric HeteroGAT Example")

    # 1. Define model parameters (assumed values)
    ope_initial_dim = 8   # Initial feature dimension of operation nodes
    ma_initial_dim = 3    # Initial feature dimension of machine nodes
    gnn_hidden_dim = 64   # Hidden dimension of GNN middle layers
    ope_embedding_dim = 32 # Final dimension of operation node embeddings
    num_attention_heads = 2 # Number of attention heads
    dropout_rate = 0.1

    # 2. Prepare dummy heterogeneous graph data
    num_opes = 10  # Assume 10 operation nodes
    num_mas = 3    # Assume 3 machine nodes

    # Node features
    ope_features = torch.randn(num_opes, ope_initial_dim)
    ma_features = torch.randn(num_mas, ma_initial_dim)

    x_dict_data = {'ope': ope_features, 'ma': ma_features}

    # Edge relations (PyG's edge_index format, shape: [2, num_edges])
    # (Source node index, target node index)
    
    # Example: Operation 0 is a predecessor of operation 1, operation 2 is a predecessor of operation 3
    edge_index_ope_precedes_ope = torch.tensor([
        [0, 2],  # Source operation (predecessor)
        [1, 3]   # Target operation (current operation)
    ], dtype=torch.long)

    # Example: Operation 1 is a successor of operation 0, operation 3 is a successor of operation 2
    edge_index_ope_succeeds_ope = torch.tensor([
        [1, 3],  # Source operation (successor)
        [0, 2]   # Target operation (current operation)
    ], dtype=torch.long)
    
    # Example: Machine 0 can process operation 4, machine 1 can process operation 5
    # Information flows from machine to operation, so source is 'ma' and target is 'ope'
    edge_index_ma_processed_by_ope = torch.tensor([
        [0, 1],  # Source machine
        [4, 5]   # Target operation
    ], dtype=torch.long)

    edge_index_dict_data = {
        ('ope', 'precedes', 'ope'): edge_index_ope_precedes_ope,
        ('ope', 'succeeds', 'ope'): edge_index_ope_succeeds_ope,
        ('ma', 'processed_by', 'ope'): edge_index_ma_processed_by_ope
        # Note: Edge relations are defined as ('source node type', 'relation name', 'target node type')
        # HeteroConv determines the keys of the output dictionary based on the target node type in this tuple
    }
    
    # Ensure device is correct (e.g., using GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Move data to device
    for key in x_dict_data:
        x_dict_data[key] = x_dict_data[key].to(device)
    for key in edge_index_dict_data:
        edge_index_dict_data[key] = edge_index_dict_data[key].to(device)

    # 3. Instantiate model
    model = HeteroGAT_for_OpeNodes(
        ope_in_dim=ope_initial_dim,
        ma_in_dim=ma_initial_dim,
        hidden_dim=gnn_hidden_dim,
        out_dim=ope_embedding_dim,
        num_heads=num_attention_heads,
        dropout=dropout_rate
    ).to(device)

    print("\nModel Structure:")
    print(model)

    # 4. Forward propagation (get operation node embeddings)
    try:
        model.train() # Set to training mode, which enables dropout
        updated_ope_embeddings = model(x_dict_data, edge_index_dict_data)
        
        print(f"\nSuccess! Updated operation node embedding shape: {updated_ope_embeddings.shape}")
        print(f"Expected shape: torch.Size([{num_opes}, {ope_embedding_dim}])")
        
        # Simple validation
        assert updated_ope_embeddings.shape == (num_opes, ope_embedding_dim)
        print("Shape assertion passed.")

    except Exception as e:
        print(f"\nError running: {e}")
        import traceback
        traceback.print_exc()

