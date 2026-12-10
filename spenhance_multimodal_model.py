import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from spenhance_model import spEnhanceGCN, spEnhanceGAT, spEnhanceOutputHead, build_grid_edge_index, batch_edge_index
from utils import get_disk_mask

class spEnhanceProteinMetaGCN(spEnhanceGCN):

    def forward(self, x, edge_index):
        residual = x
        x = self.conv(x, edge_index)
        x = F.leaky_relu(x, negative_slope=0.1)
        if self.residual:
            x = x + residual
        elif hasattr(self, 'res_proj'):
            x = x + self.res_proj(residual)
        return x

class spEnhanceProteinMeta(pl.LightningModule):

    def __init__(self, lr, num_features, num_transcript_genes, num_protein_targets, ori_radius, bias=False, graph_model='gcn', gat_heads=1, transcript_loss_weight=1.0, protein_loss_weight=1.0, protein_loss='mse', huber_beta=1.0):
        super().__init__()
        if transcript_loss_weight < 0 or protein_loss_weight < 0:
            raise ValueError('Loss weights must be non-negative.')
        if transcript_loss_weight + protein_loss_weight <= 0:
            raise ValueError('At least one modality loss weight must be positive.')
        protein_loss = protein_loss.lower()
        if protein_loss not in {'mse', 'huber'}:
            raise ValueError("protein_loss must be 'mse' or 'huber'.")
        for label, sizes in (('RNA', num_transcript_genes), ('modality', num_protein_targets)):
            if not sizes or any((not isinstance(n, (int, np.integer)) or n < 1 for n in sizes)):
                raise ValueError(f'{label} head sizes must be nonempty positive integers')
        if graph_model.lower() not in {'gcn', 'gat'}:
            raise ValueError('graph_model must be gcn or gat')
        if num_features < 1 or not np.isfinite(ori_radius) or ori_radius < 16:
            raise ValueError('Positive feature dimension and ori_radius >= 16 are required')
        if not np.isfinite([lr, transcript_loss_weight, protein_loss_weight, huber_beta]).all():
            raise ValueError('Learning rate, weights and huber_beta must be finite')
        if lr <= 0 or huber_beta <= 0:
            raise ValueError('Learning rate and huber_beta must be positive')
        self.lr = lr
        self.ori_radius = ori_radius
        self.graph_model = graph_model.lower()
        self.transcript_loss_weight = float(transcript_loss_weight)
        self.protein_loss_weight = float(protein_loss_weight)
        self.protein_loss = protein_loss
        self.huber_beta = float(huber_beta)
        block_cls = {'gcn': spEnhanceProteinMetaGCN, 'gat': spEnhanceGAT}[self.graph_model]
        block_kwargs = {'bias': bias}
        if self.graph_model == 'gat':
            block_kwargs['heads'] = gat_heads
        self.conv1 = block_cls(num_features, 512, **block_kwargs)
        self.conv2 = block_cls(512, 512, **block_kwargs)
        self.transcript_branch = block_cls(512, 512, **block_kwargs)
        self.protein_branch = block_cls(512, 512, **block_kwargs)
        self.transcript_output = nn.ModuleList([spEnhanceOutputHead(512, num, alpha=0.01, beta=0.01, bias=bias) for num in num_transcript_genes])
        self.protein_output = nn.ModuleList([spEnhanceOutputHead(512, num, alpha=0.01, beta=0.01, bias=bias) for num in num_protein_targets])
        self.save_hyperparameters()

    def _encode_shared(self, x):
        x = x.float()
        batch_size, num_nodes, channels = x.shape
        side = int(num_nodes ** 0.5)
        if side < 2 or side * side != num_nodes:
            raise ValueError('spEnhance graph input must be a square patch with side >= 2')
        if channels != self.hparams.num_features:
            raise ValueError('Feature channels do not match the checkpoint/model configuration')
        edge_index_single = build_grid_edge_index(side, side)
        edge_index = batch_edge_index(edge_index_single, batch_size, num_nodes)
        x = x.reshape(batch_size * num_nodes, channels)
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        x = F.dropout(x, 0.5, training=self.training)
        return (x, edge_index, batch_size, num_nodes)

    def forward(self, x):
        shared_hidden, edge_index, batch_size, num_nodes = self._encode_shared(x)
        transcript_hidden = self.transcript_branch(shared_hidden, edge_index)
        protein_hidden = self.protein_branch(shared_hidden, edge_index)
        transcript_outputs = [head(transcript_hidden) for head in self.transcript_output]
        protein_outputs = [head(protein_hidden) for head in self.protein_output]
        transcript_out = torch.cat(transcript_outputs, dim=-1).view(batch_size, num_nodes, -1)
        protein_out = torch.cat(protein_outputs, dim=-1).view(batch_size, num_nodes, -1)
        return (transcript_out, protein_out)

    def predict_modalities(self, x):
        return self.forward(x)

    def _masked_means(self, x):
        mask = get_disk_mask(self.ori_radius / 16)
        mask = torch.BoolTensor(mask).to(self.device)
        transcript_pred, protein_pred = self.forward(x)
        transcript_pred = transcript_pred.reshape(transcript_pred.shape[0], mask.shape[0], mask.shape[1], transcript_pred.shape[2])
        transcript_pred = torch.masked_select(transcript_pred, mask.unsqueeze(0).unsqueeze(-1)).view(transcript_pred.shape[0], -1, transcript_pred.shape[-1])
        transcript_mean_pred = transcript_pred.mean(-2)
        protein_pred = protein_pred.reshape(protein_pred.shape[0], mask.shape[0], mask.shape[1], protein_pred.shape[2])
        protein_pred = torch.masked_select(protein_pred, mask.unsqueeze(0).unsqueeze(-1)).view(protein_pred.shape[0], -1, protein_pred.shape[-1])
        protein_mean_pred = protein_pred.mean(-2)
        return (transcript_mean_pred, protein_mean_pred)

    def shared_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            x_rna, transcript_target = batch['rna']
            x_modality, protein_target = batch['modality']
            transcript_mean_pred = self._masked_means(x_rna)[0]
            protein_mean_pred = self._masked_means(x_modality)[1]
        else:
            x, transcript_target, protein_target = batch
            transcript_mean_pred, protein_mean_pred = self._masked_means(x)
        transcript_loss = ((transcript_mean_pred - transcript_target) ** 2).mean()
        if self.protein_loss == 'huber':
            protein_loss = F.smooth_l1_loss(protein_mean_pred, protein_target, beta=self.huber_beta)
        else:
            protein_loss = ((protein_mean_pred - protein_target) ** 2).mean()
        total_weight = self.transcript_loss_weight + self.protein_loss_weight
        total_loss = (self.transcript_loss_weight * transcript_loss + self.protein_loss_weight * protein_loss) / total_weight
        return (total_loss, transcript_loss, protein_loss)

    def _logged_losses(self, total_loss, transcript_loss, protein_loss):
        if self.protein_loss == 'mse':
            return (total_loss ** 0.5, transcript_loss ** 0.5, protein_loss ** 0.5)
        return (total_loss, transcript_loss ** 0.5, protein_loss)

    def training_step(self, batch, batch_idx):
        total_loss, transcript_loss, protein_loss = self.shared_step(batch, batch_idx)
        loss_log, transcript_log, protein_log = self._logged_losses(total_loss, transcript_loss, protein_loss)
        log_kwargs = {'batch_size': len(batch['rna'][0])} if isinstance(batch, dict) else {}
        self.log('loss_train', loss_log, prog_bar=True, **log_kwargs)
        self.log('loss_transcript_train', transcript_log, prog_bar=False, **log_kwargs)
        self.log('loss_protein_train', protein_log, prog_bar=False, **log_kwargs)
        return total_loss

    def on_validation_epoch_start(self):
        self._independent_validation = None

    def validation_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            if self._independent_validation is None:
                self._independent_validation = {'rna': [0.0, 0], 'modality': [0.0, 0]}
            for key, branch in (('rna', 0), ('modality', 1)):
                if batch[key] is None:
                    continue
                x, target = batch[key]
                pred = self._masked_means(x)[branch]
                if key == 'modality' and self.protein_loss == 'huber':
                    loss = F.smooth_l1_loss(pred, target, beta=self.huber_beta)
                else:
                    loss = ((pred - target) ** 2).mean()
                self._independent_validation[key][0] += loss.detach().double() * len(target)
                self._independent_validation[key][1] += len(target)
            return
        total_loss, transcript_loss, protein_loss = self.shared_step(batch, batch_idx)
        loss_log, transcript_log, protein_log = self._logged_losses(total_loss, transcript_loss, protein_loss)
        self.log('loss_val', loss_log, prog_bar=True)
        self.log('loss_transcript_val', transcript_log, prog_bar=False)
        self.log('loss_protein_val', protein_log, prog_bar=False)
        return total_loss

    def on_validation_epoch_end(self):
        if self._independent_validation is None:
            return
        stats = self._independent_validation
        rna = stats['rna'][0] / stats['rna'][1]
        modality = stats['modality'][0] / stats['modality'][1]
        total = (self.transcript_loss_weight * rna + self.protein_loss_weight * modality) / (self.transcript_loss_weight + self.protein_loss_weight)
        values = self._logged_losses(total, rna, modality)
        for name, value in zip(('loss_val', 'loss_transcript_val', 'loss_protein_val'), values):
            self.log(name, value, prog_bar=name == 'loss_val', on_epoch=True, batch_size=1)

    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.lr)
