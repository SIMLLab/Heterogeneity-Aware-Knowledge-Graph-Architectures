import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class KGANS(nn.Module):

    def __init__(self, args, n_entitys, n_relations, e_dim, r_dim,
                 adj_entity, adj_relation, agg_method='Bi-Interaction'):
        super(KGANS, self).__init__()

        # ------- Embeddings & hyperparams -------
        self.entity_embs = nn.Embedding(n_entitys, e_dim, max_norm=1)
        self.relation_embs = nn.Embedding(n_relations, r_dim, max_norm=1)

        self.dropout = args.dropout
        self.n_iter = args.n_iter
        self.dim = e_dim
        self.n_heads = args.n_heads

        # >>> adj_entity  adj_relation 
        self.register_buffer('adj_entity', adj_entity)
        self.register_buffer('adj_relation', adj_relation)

        self.WW = nn.Linear(256, 128, bias=False)

        # Attention network for GAT message passing
        self.attention = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim, bias=False),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim, bias=False),
            nn.ReLU(),
            nn.Linear(self.dim, 1, bias=False),
            nn.Sigmoid(),
        )
        
      
        self.Wx_layers = nn.ModuleList([
            nn.Linear(self.dim, self.dim, bias=False) 
            for _ in range(self.n_heads)
        ])
        
        self._init_weight()

        self.dropout_layer = nn.Dropout(self.dropout)

        # Aggregation configs
        self.agg_method = agg_method
        self.agg = 'concat'
        self.leakyRelu = nn.LeakyReLU(negative_slope=0.2)

        if agg_method == 'concat':
            self.W_concat = nn.Linear(e_dim * 2, e_dim)
        else:
            self.W1 = nn.Linear(e_dim * self.n_heads, e_dim * 2)
            if agg_method == 'Bi-Interaction':
                self.W2 = nn.Linear(e_dim * self.n_heads, e_dim * 2)

        if self.agg == 'concat':
            self.final_dim = self.dim + self.n_iter * (self.dim * 2)
        else:
            self.final_dim = self.dim

        # ------- GCL hyperparams & projection head -------
        self.gcl_tau = getattr(args, 'gcl_tau', 0.2)
        self.gcl_feat_drop = getattr(args, 'gcl_feat_drop', 0.2)
        self.gcl_weight = getattr(args, 'gcl_weight', 0.0)

        self.proj = nn.Sequential(
            nn.Linear(self.final_dim, self.dim, bias=False),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim, bias=False)
        )

    # -------- init weights --------
    def _init_weight(self):
        nn.init.xavier_uniform_(self.entity_embs.weight)
        nn.init.xavier_uniform_(self.relation_embs.weight)
        for layer in self.attention:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        # >>> Wx layers 
        for layer in self.Wx_layers:
            nn.init.xavier_uniform_(layer.weight)

    # -------- read neighbors (cells) --------
    def get_neighbors_cell(self, cells):
        """
        cells: LongTensor [B] on GPU
        returns:
          neighbor_entities_embs: list of tensors [B, n_neighbors, e_dim]
          neighbor_relations_embs: list of tensors [B, n_neighbors, r_dim]
        """
        device = cells.device
        cells = cells.view((-1, 1))
        entities = [cells]
        relations = []

        for h in range(self.n_iter):
           
            entities_cpu = entities[h].cpu()
            
            neighbor_entities = self.adj_entity[entities_cpu].view(
                (entities[h].shape[0], -1)
            ).to(device)  
            
            neighbor_relations = self.adj_relation[entities_cpu].view(
                (entities[h].shape[0], -1)
            ).to(device)

            entities.append(neighbor_entities)
            relations.append(neighbor_relations)

       
        neighbor_entities_embs = [self.entity_embs(entity) for entity in entities]
        neighbor_relations_embs = [self.relation_embs(relation) for relation in relations]
        return neighbor_entities_embs, neighbor_relations_embs

    # -------- read neighbors (drugs) --------
    def get_neighbors_drug(self, drugs):
        device = drugs.device
        drugs = drugs.view((-1, 1))
        entities = [drugs]
        relations = []

        for h in range(self.n_iter):
            entities_cpu = entities[h].cpu()
            
            neighbor_entities = self.adj_entity[entities_cpu].view(
                (entities[h].shape[0], -1)
            ).to(device)
            
            neighbor_relations = self.adj_relation[entities_cpu].view(
                (entities[h].shape[0], -1)
            ).to(device)

            entities.append(neighbor_entities)
            relations.append(neighbor_relations)

        neighbor_entities_embs = [self.entity_embs(entity) for entity in entities]
        neighbor_relations_embs = [self.relation_embs(relation) for relation in relations]
        return neighbor_entities_embs, neighbor_relations_embs

    # -------- layer aggregation across hops --------
    def sum_aggregator(self, embs):
        e_u = embs[0]
        if self.agg == 'concat':
            for i in range(1, len(embs)):
                e_u = torch.cat((embs[i], e_u), dim=-1)
        elif self.agg == 'sum':
            for i in range(1, len(embs)):
                e_u += self.WW(embs[i])
        return e_u

    # -------- multi-head GAT message passing --------
    def GATMessagePass(self, h_embs, r_embs, t_embs):
        """
        h_embs: [B, n_neigh, e_dim]
        r_embs: [B, n_neigh, r_dim]
        t_embs: [B, n_neigh, e_dim]
        returns: concatenated heads [B, n_heads*e_dim]
        """
        muti = []
        for head_idx in range(self.n_heads):
            att_weights = self.attention(torch.cat((h_embs, r_embs), dim=-1)).squeeze(-1)
            att_weights_norm = F.softmax(att_weights, dim=-1)
            emb_i = torch.mul(att_weights_norm.unsqueeze(-1), t_embs)
            
            emb_i = self.Wx_layers[head_idx](emb_i.sum(dim=1))
            muti.append(emb_i)
        all_emb_i = torch.cat(muti, dim=-1)
        return all_emb_i

    # -------- node aggregation (within a hop) --------
    def aggregate(self, h_embs, Nh_embs, agg_method='Bi-Interaction'):
        if agg_method == 'Bi-Interaction':
            return self.leakyRelu(self.W1(h_embs + Nh_embs)) + self.leakyRelu(self.W2(h_embs * Nh_embs))
        elif agg_method == 'concat':
            return self.leakyRelu(self.W_concat(torch.cat([h_embs, Nh_embs], dim=-1)))
        else:
            return self.leakyRelu(self.W1(h_embs + Nh_embs))

    # -------- encoders --------
    def encode_cell(self, c):
        t_embs, r_embs = self.get_neighbors_cell(c)
        h_embs = self.entity_embs(c)
        t_vectors_next_iter = [h_embs]
        
        for i in range(self.n_iter):
            if i == 0:
                h_broadcast_embs = torch.cat([torch.unsqueeze(h_embs, 1) for _ in range(t_embs[i + 1].shape[1])], dim=1)
                vector = self.GATMessagePass(h_broadcast_embs, r_embs[i], t_embs[i + 1])
                vector = self.leakyRelu(vector)
                h_expanded = torch.cat([h_embs for _ in range(self.n_heads)], dim=1)
                cell_embs_1 = self.aggregate(h_expanded, vector, self.agg_method)
                t_vectors_next_iter.append(cell_embs_1)
            else:
                h_broadcast_embs = torch.cat(
                    [torch.unsqueeze(torch.sum(t_embs[i], dim=1), 1) for _ in range(t_embs[i + 1].shape[1])], dim=1)
                vector = self.GATMessagePass(h_broadcast_embs, r_embs[i], t_embs[i + 1])
                vector = self.leakyRelu(vector)
                embs = torch.cat([torch.sum(t_embs[i], dim=1) for _ in range(self.n_heads)], dim=1)
                cell_embs_1 = self.aggregate(embs, vector, self.agg_method)
                t_vectors_next_iter.append(cell_embs_1)
                
        z = self.sum_aggregator(t_vectors_next_iter)
        return z

    def encode_drug(self, u):
        t_embs, r_embs = self.get_neighbors_drug(u)
        h_embs = self.entity_embs(u)
        t_vectors_next_iter = [h_embs]
        
        for i in range(self.n_iter):
            if i == 0:
                h_broadcast_embs = torch.cat([torch.unsqueeze(h_embs, 1) for _ in range(t_embs[i + 1].shape[1])], dim=1)
                vector = self.GATMessagePass(h_broadcast_embs, r_embs[i], t_embs[i + 1])
                vector = self.leakyRelu(vector)
                h_expanded = torch.cat([h_embs for _ in range(self.n_heads)], dim=1)
                drug_embs_1 = self.aggregate(h_expanded, vector, self.agg_method)
                t_vectors_next_iter.append(drug_embs_1)
            else:
                h_broadcast_embs = torch.cat(
                    [torch.unsqueeze(torch.sum(t_embs[i], dim=1), 1) for _ in range(t_embs[i + 1].shape[1])], dim=1)
                vector = self.GATMessagePass(h_broadcast_embs, r_embs[i], t_embs[i + 1])
                vector = self.leakyRelu(vector)
                embs = torch.cat([torch.sum(t_embs[i], dim=1) for _ in range(self.n_heads)], dim=1)
                drug_embs_1 = self.aggregate(embs, vector, self.agg_method)
                t_vectors_next_iter.append(drug_embs_1)
                
        z = self.sum_aggregator(t_vectors_next_iter)
        return z

    # -------- forward logits --------
    def forward(self, u1, u2, c):
        cell_embs  = self.encode_cell(c)
        drug1_embs = self.encode_drug(u1)
        drug2_embs = self.encode_drug(u2)

        self.cell_embs  = cell_embs
        self.drug2_embs = drug2_embs

        combine_drug = torch.max(drug1_embs, drug2_embs)
        logits = torch.sigmoid((combine_drug * cell_embs).sum(dim=1))
        return logits

    # ====================== GCL (contrastive branch) ======================

    def _two_views(self, z):
        z1 = F.dropout(z, p=self.gcl_feat_drop, training=True)
        z2 = F.dropout(z, p=self.gcl_feat_drop, training=True)
        return z1, z2

    def _project_and_normalize(self, z):
        z = self.proj(z)
        z = F.normalize(z, dim=1)
        return z

    def _info_nce(self, z1, z2, tau):
        B = z1.size(0)
        sim = torch.mm(z1, z2.t()) / tau
        labels = torch.arange(B, device=z1.device)
        loss = F.cross_entropy(sim, labels)
        return loss

    def gcl_loss(self, u1, u2, c):
        z_d1 = self.encode_drug(u1)
        z_d2 = self.encode_drug(u2)
        z_c  = self.encode_cell(c)

        d1_v1, d1_v2 = self._two_views(z_d1)
        d2_v1, d2_v2 = self._two_views(z_d2)
        c_v1,  c_v2  = self._two_views(z_c)

        d1_v1 = self._project_and_normalize(d1_v1)
        d1_v2 = self._project_and_normalize(d1_v2)
        d2_v1 = self._project_and_normalize(d2_v1)
        d2_v2 = self._project_and_normalize(d2_v2)
        c_v1  = self._project_and_normalize(c_v1)
        c_v2  = self._project_and_normalize(c_v2)

        loss_d1 = self._info_nce(d1_v1, d1_v2, self.gcl_tau)
        loss_d2 = self._info_nce(d2_v1, d2_v2, self.gcl_tau)
        loss_c  = self._info_nce(c_v1,  c_v2,  self.gcl_tau)

        return (loss_d1 + loss_d2 + loss_c) / 3.0

