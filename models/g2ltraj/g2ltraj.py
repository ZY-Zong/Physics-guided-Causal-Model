import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import special
from torch import optim
from torch.distributions import MultivariateNormal, Laplace
from torch.optim.lr_scheduler import MultiStepLR

from ..utils import random_mask

# from unitraj.models.base_model.base_model import BaseModel
from models.base_model.base_model import BaseModel
'''code from https://github.com/Zhanwei-Z/G2LTraj'''
from .anchor import ETAnchor
from .descriptor import ETDescriptor

class MLP(nn.Module):
    def __init__(self, in_channel, out_channel, hidden=64, bias=True, activation="relu", norm='layer'):
        super(MLP, self).__init__()

        # define the activation function
        self.norm = norm
        if activation == "relu":
            act_layer = nn.ReLU
        elif activation == "relu6":
            act_layer = nn.ReLU6
        elif activation == "leaky":
            act_layer = nn.LeakyReLU
        elif activation == "prelu":
            act_layer = nn.PReLU
        else:
            raise NotImplementedError

        # define the normalization function
        if norm == "layer":
            norm_layer = nn.LayerNorm
        elif norm == "batch":
            norm_layer = nn.BatchNorm1d
        # else:
        #     raise NotImplementedError

        # insert the layers
        self.linear1 = nn.Linear(in_channel, hidden, bias=bias)
        if out_channel != 3:
            self.linear1.apply(self._init_weights)
        self.linear2 = nn.Linear(hidden, out_channel, bias=bias)
        if out_channel != 3:
            self.linear2.apply(self._init_weights)
        if self.norm:
            self.norm1 = norm_layer(hidden)
            self.norm2 = norm_layer(out_channel)
        if activation == "prelu":
            self.act1 = act_layer()
            self.act2 = act_layer()
        else:
            self.act1 = act_layer(inplace=True)
            self.act2 = act_layer(inplace=True)
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.constant_(m.weight, 0)
            torch.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.linear1(x)
        if self.norm:
            out = self.norm1(out)
        out = self.act1(out)
        out = self.linear2(out)
        if self.norm:
            out = self.norm2(out)
        return self.act2(out)

class PositionalEncoding_g2l(nn.Module):
    """Positional Encoding Layer
    
    Args:
        num_hiddens (int): Input data's embedding dimension.
        max_len (int): Input sequence's maximum length.
    """
    def __init__(self, num_hiddens=2, max_len=20):
        super().__init__()  # Simplified super call in Python 3

        # Create the positional encoding matrix
        self.P = torch.zeros((max_len, num_hiddens))

        # Calculate positional encodings
        position = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)
        div_term = torch.pow(10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)

        # Apply sine to even indices and cosine to odd indices
        self.P[:, 0::2] = torch.sin(position / div_term)
        self.P[:, 1::2] = torch.cos(position / div_term)

    def forward(self, x):
        # Add positional encoding to input tensor
        # Assuming x is of shape (batch_size, seq_len, num_hiddens)
        x = x + self.P[:x.size(1), :].to(x.device)  # Adjust P to the input length
        return x

class MapEncoderCNN(nn.Module):
    '''
    Regular CNN encoder for road image.
    '''

    def __init__(self, d_k=64, dropout=0.1, c=10):
        super(MapEncoderCNN, self).__init__()
        self.dropout = dropout
        self.c = c
        init_ = lambda m: init(m, nn.init.xavier_normal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))
        # MAP ENCODER
        fm_size = 7
        self.map_encoder = nn.Sequential(
            init_(nn.Conv2d(3, 32, kernel_size=4, stride=1)), nn.ReLU(),
            init_(nn.Conv2d(32, 32, kernel_size=4, stride=2)), nn.ReLU(),
            init_(nn.Conv2d(32, 32, kernel_size=3, stride=2)), nn.ReLU(),
            init_(nn.Conv2d(32, 32, kernel_size=3, stride=2)), nn.ReLU(),
            init_(nn.Conv2d(32, fm_size * self.c, kernel_size=2, stride=2)), nn.ReLU(),
            nn.Dropout2d(p=self.dropout)
        )
        self.map_feats = nn.Sequential(
            init_(nn.Linear(7 * 7 * fm_size, d_k)), nn.ReLU(),
            init_(nn.Linear(d_k, d_k)), nn.ReLU(),
        )
        self.fisher_information = None
        self.optimal_params = None

    def forward(self, roads):
        '''
        :param roads: road image with size (B, 128, 128, 3)
        :return: road features, with one for every mode (B, c, d_k)
        '''
        B = roads.size(0)  # batch size
        return self.map_feats(self.map_encoder(roads).view(B, self.c, -1))


class MapEncoderPts(nn.Module):
    '''
    This class operates on the road lanes provided as a tensor with shape
    (B, num_road_segs, num_pts_per_road_seg, k_attr+1)
    '''

    def __init__(self, d_k, map_attr=3, dropout=0.1):
        super(MapEncoderPts, self).__init__()
        self.dropout = dropout
        self.d_k = d_k
        self.map_attr = map_attr
        init_ = lambda m: init(m, nn.init.xavier_normal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))

        self.road_pts_lin = nn.Sequential(init_(nn.Linear(map_attr, self.d_k)))
        self.road_pts_attn_layer = nn.MultiheadAttention(self.d_k, num_heads=8, dropout=self.dropout)
        self.norm1 = nn.LayerNorm(self.d_k, eps=1e-5)
        self.norm2 = nn.LayerNorm(self.d_k, eps=1e-5)
        self.map_feats = nn.Sequential(
            init_(nn.Linear(self.d_k, self.d_k)), nn.ReLU(), nn.Dropout(self.dropout),
            init_(nn.Linear(self.d_k, self.d_k)),
        )

    def get_road_pts_mask(self, roads):
        road_segment_mask = torch.sum(roads[:, :, :, -1], dim=2) == 0
        road_pts_mask = (1.0 - roads[:, :, :, -1]).type(torch.BoolTensor).to(roads.device).view(-1, roads.shape[2])
        road_pts_mask[:, 0][road_pts_mask.sum(-1) == roads.shape[2]] = False  # Ensures no NaNs due to empty rows.
        return road_segment_mask, road_pts_mask

    def forward(self, roads, agents_emb):
        '''
        :param roads: (B, S, P, k_attr+1)  where B is batch size, S is num road segments, P is
        num pts per road segment.
        :param agents_emb: (T_obs, B, d_k) where T_obs is the observation horizon. THis tensor is obtained from
        AutoBot's encoder, and basically represents the observed socio-temporal context of agents.
        :return: embedded road segments with shape (S)
        '''
        B = roads.shape[0]
        S = roads.shape[1]
        P = roads.shape[2]
        road_segment_mask, road_pts_mask = self.get_road_pts_mask(roads)
        road_pts_feats = self.road_pts_lin(roads[:, :, :, :self.map_attr]).view(B * S, P, -1).permute(1, 0, 2)

        # Combining information from each road segment using attention with agent contextual embeddings as queries.
        agents_emb = agents_emb[-1].unsqueeze(2).repeat(1, 1, S, 1).view(-1, self.d_k).unsqueeze(0)
        road_seg_emb = self.road_pts_attn_layer(query=agents_emb, key=road_pts_feats, value=road_pts_feats,
                                                key_padding_mask=road_pts_mask)[0]
        road_seg_emb = self.norm1(road_seg_emb)
        road_seg_emb2 = road_seg_emb + self.map_feats(road_seg_emb)
        road_seg_emb2 = self.norm2(road_seg_emb2)
        road_seg_emb = road_seg_emb2.view(B, S, -1)

        return road_seg_emb.permute(1, 0, 2), road_segment_mask


def init(module, weight_init, bias_init, gain=1):
    '''
    This function provides weight and bias initializations for linear layers.
    '''
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_parameter('pe', nn.Parameter(pe, requires_grad=False))

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class OutputModel(nn.Module):
    '''
    This class operates on the output of AutoBot-Ego's decoder representation. It produces the parameters of a
    bivariate Gaussian distribution.
    '''

    def __init__(self, d_k=64):
        super(OutputModel, self).__init__()
        self.d_k = d_k
        init_ = lambda m: init(m, nn.init.xavier_normal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))
        self.observation_model = nn.Sequential(
            init_(nn.Linear(d_k, d_k)), nn.ReLU(),
            init_(nn.Linear(d_k, d_k)), nn.ReLU(),
            init_(nn.Linear(d_k, 5))
        )
        self.min_stdev = 0.01

    def forward(self, agent_decoder_state):
        T = agent_decoder_state.shape[0]
        BK = agent_decoder_state.shape[1]
        pred_obs = self.observation_model(agent_decoder_state.reshape(-1, self.d_k)).reshape(T, BK, -1)

        x_mean = pred_obs[:, :, 0]
        y_mean = pred_obs[:, :, 1]
        x_sigma = F.softplus(pred_obs[:, :, 2]) + self.min_stdev
        y_sigma = F.softplus(pred_obs[:, :, 3]) + self.min_stdev
        rho = torch.tanh(pred_obs[:, :, 4]) * 0.9  # for stability
        return torch.stack([x_mean, y_mean, x_sigma, y_sigma, rho], dim=2)

class EigenTrajectory(nn.Module):
    r"""The EigenTrajectory model

    Args:
        config (DotDict): The hyper-parameters
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.t_obs, self.t_pred = config['past_len'], config['future_len']
        self.obs_svd, self.pred_svd = config['obs_svd'], config['pred_svd']
        self.k = config['k']
        self.s = config['num_modes']
        self.dim = config['traj_dim']
        self.out_dim = 2

        self.ET_m_descriptor = ETDescriptor(hyper_params=config, norm_sca=True)
        self.ET_s_descriptor = ETDescriptor(hyper_params=config, norm_sca=False)
        self.ET_m_anchor = ETAnchor(hyper_params=config)
        self.ET_s_anchor = ETAnchor(hyper_params=config)
        if self.config['use_rnn']:
            self.MLP1 = MLP(self.t_pred*self.out_dim, self.out_dim, hidden=self.out_dim, bias=True, activation="prelu", norm=False)
            self.pe = PositionalEncoding_g2l(num_hiddens=self.out_dim, max_len=self.t_pred+1)

            self.MLP2 = MLP(self.out_dim*3, self.out_dim, hidden=self.out_dim, bias=True, activation="prelu", norm=False)
            self.output_next2 = nn.Linear(self.out_dim, self.out_dim)
            torch.nn.init.constant_(self.output_next2.weight, 0)
            torch.nn.init.constant_(self.output_next2.bias, 0)

            self.MLP4 = MLP(self.out_dim*3, self.out_dim, hidden=self.out_dim, bias=True, activation="prelu", norm=False)
            self.output_next4 = nn.Linear(self.out_dim, self.out_dim)
            torch.nn.init.constant_(self.output_next4.weight, 0)
            torch.nn.init.constant_(self.output_next4.bias, 0)

            self.MLP8 = MLP(self.out_dim*3, self.out_dim, hidden=self.out_dim, bias=True, activation="prelu", norm=False)
            self.output_next8 = nn.Linear(self.out_dim, self.out_dim)
            torch.nn.init.constant_(self.output_next8.weight, 0)
            torch.nn.init.constant_(self.output_next8.bias, 0)

            self.MLP_w = MLP(self.out_dim, 3, hidden=self.out_dim, bias=True, activation="prelu", norm=False)
            self.output_next_w = nn.Linear(3, 3)
            self.output_next_w.weight = nn.Parameter(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))\
                .to(self.output_next_w.weight.device)
            torch.nn.init.constant_(self.output_next_w.bias, 0)
            initial_value = torch.zeros(self.t_pred+1, self.out_dim)
            self.pos_embedding = nn.Parameter(initial_value).to(self.output_next_w.weight.device)

    def calculate_parameters(self, obs_traj, pred_traj):
        r"""Calculate the ET descriptors of the EigenTrajectory model

        Args:
            obs_traj (torch.Tensor): The observed trajectory
            pred_traj (torch.Tensor): The predicted trajectory

        Note:
            This function should be called once before training the model.
        """

        # Mask out static trajectory
        obs_s_traj, pred_s_traj = obs_traj, pred_traj

        # Descriptor initialization
        data_s = self.ET_s_descriptor.parameter_initialization(obs_s_traj, pred_s_traj)

        # Anchor generation
        self.ET_s_anchor.anchor_generation(*data_s)

    def inter_value(self, pred_traj_step_start, step, encoder_traj, mlp, output_next, pred_traj_recon):
        p1, p2 = pred_traj_step_start.shape[0], pred_traj_step_start.shape[1]  ## 0为
        if self.config.use_dynamic_pe:
            pred_traj_step_start = self.pos_embedding[::step, :].to(pred_traj_step_start.device) \
                                       .expand(p1, p2, -1, -1) * 0.01 + pred_traj_step_start
        else:
            pred_traj_step_start = self.pe.P[::step, :].to(pred_traj_step_start.device)\
                                       .expand(p1, p2, -1, -1)*0.01 + pred_traj_step_start
        long_inter = pred_traj_step_start.shape[2] - 1
        pred_traj_step_inter = torch.cat([pred_traj_step_start[:, :, :-1, :],
                                          pred_traj_step_start[:, :, 1:, :],
                                          encoder_traj.unsqueeze(2).repeat(1, 1, long_inter, 1)], dim=-1)

        pred_traj_step_inter = mlp(pred_traj_step_inter)
        pred_traj_step_inter = output_next(pred_traj_step_inter)\
                               + (pred_traj_step_start[:, :, :-1, :] + pred_traj_step_start[:, :, 1:, :])/2
        pred_traj_recon1 = pred_traj_recon.clone()
        if step == 8:
            pred_traj_recon1[:, :, step // 2:step // 2+7, :] = pred_traj_step_inter
            # pred_traj_recon1[:, :, step // 2:step // 2+1, :] = pred_traj_step_inter
        else:
            pred_traj_recon1[:, :, step//2::step, :] = pred_traj_step_inter
        return pred_traj_recon1

    @staticmethod
    def error_single(pred_traj_recon,pred_traj, flag='minade'):
        if flag=='minade':
            error_recon = (pred_traj_recon - pred_traj.unsqueeze(dim=0)).norm(p=2, dim=-1)
            error_recon = error_recon.mean(dim=-1).min(dim=0)[0]
        elif flag=='minfde':
            error_recon = (pred_traj_recon - pred_traj.unsqueeze(dim=0)).norm(p=2, dim=-1)
            error_recon = error_recon[:, :, -1].min(dim=0)[0]
        return error_recon

    def forward(self, obs_traj, model_out, pred_traj=None, addl_info=None):
        r"""The forward function of the EigenTrajectory model

        Args:
            obs_traj (torch.Tensor): The observed trajectory
            model_out (torch.Tensor): The autobot predicted trajectory
            pred_traj (torch.Tensor): The gt predicted trajectory (optional, for training only)
            addl_info (dict): The additional information (optional, if baseline model requires)

        Returns:
            output (dict): The output of the model (recon_traj, loss, etc.)
        """
        n_ped = obs_traj.size(0)

        # Reconstruction
        pred_traj_recon = model_out.permute(1, 0, 2, 3)

        if self.config['use_rnn']:
            encoder_traj = self.MLP1(pred_traj_recon.reshape(pred_traj_recon.shape[0], pred_traj_recon.shape[1], -1))
            # encoder_traj = encoder_traj.unsqueeze(2).repeat(1, 1, 6, 1)
            in_end = pred_traj_recon.shape[2]
            pred_traj_recon_extra = 2*pred_traj_recon[:, :, in_end-1:in_end, :] \
                                    - pred_traj_recon[:, :, in_end-2:in_end-1, :]
            pred_traj_recon_1 = torch.cat([pred_traj_recon, pred_traj_recon_extra], dim=-2)

            if self.config.get("step_2", True):
                step = 2
                pred_traj_step_start = pred_traj_recon_1[:, :, ::step, :]

                pred_traj_recon_2 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                     self.MLP2, self.output_next2, pred_traj_recon_1)
                output = {"recon_traj": pred_traj_recon_2[:, :, :-1, :]}

            if self.config.get("step_4", True):
                step = 4
                pred_traj_step_start = pred_traj_recon_1[:, :, ::step, :]
                pred_traj_recon_4 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                    self.MLP4, self.output_next4, pred_traj_recon_1)
                step = 2
                pred_traj_step_start = pred_traj_recon_4[:, :, ::step, :]
                pred_traj_recon_4 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                    self.MLP2, self.output_next2, pred_traj_recon_4)

                output = {"recon_traj": pred_traj_recon_4[:, :, :-1, :]}

            if self.config.get("step_8", True):
                step = 8
                pred_traj_step_start = pred_traj_recon_1[:, :, ::step, :]
                pred_traj_recon_8 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                     self.MLP8, self.output_next8, pred_traj_recon_1)
                step = 4
                pred_traj_step_start = pred_traj_recon_8[:, :, ::step, :]
                pred_traj_recon_8 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                     self.MLP4, self.output_next4, pred_traj_recon_8)

                step = 2
                pred_traj_step_start = pred_traj_recon_8[:, :, ::step, :]
                pred_traj_recon_8 = self.inter_value(pred_traj_step_start, step, encoder_traj,
                                                     self.MLP2, self.output_next2, pred_traj_recon_8)

                output = {"recon_traj": pred_traj_recon_8[:, :, :-1, :]}

            if self.config.get("fusion", True):
                # assert (self.hyper_params.get("step_2", True) + self.hyper_params.get("step_4", True)
                #         + self.hyper_params.get("step_8", True)) == 3,\
                #     "The number of fusion heads should be equal to 3."
                head_weights = self.MLP_w(encoder_traj)
                head_weights = self.output_next_w(head_weights)
                head_weights = torch.softmax(head_weights, dim=-1)
                output["head_weights"] = head_weights
                if pred_traj is not None:
                    if self.config.get('extrapolation', True):
                        out_len = 50
                        error_recon_2 = self.error_single(pred_traj_recon_2[:, :, :out_len, :], pred_traj[:, :out_len, :], flag='minade')
                        error_recon_4 = self.error_single(pred_traj_recon_4[:, :, :out_len, :], pred_traj[:, :out_len, :], flag='minade')
                        error_recon_8 = self.error_single(pred_traj_recon_8[:, :, :out_len, :], pred_traj[:, :out_len, :], flag='minade')
                        error_recon = torch.cat([error_recon_2.unsqueeze(dim=-1),error_recon_4.unsqueeze(dim=-1),
                                error_recon_8.unsqueeze(dim=-1)], dim=-1)
                        min_indices = torch.argmin(error_recon, dim=1)
                        gt_error = torch.zeros_like(error_recon).to(error_recon.device).to(error_recon.dtype)
                        gt_error.scatter_(1, min_indices.unsqueeze(1), 1)
                        gt_error = gt_error.unsqueeze(dim=0).expand(head_weights.shape[0],-1,-1)
                        output["gt_error"] = gt_error
                    else:
                        error_recon_2 = self.error_single(pred_traj_recon_2[:, :, :-1, :], pred_traj, flag='minade')
                        error_recon_4 = self.error_single(pred_traj_recon_4[:, :, :-1, :], pred_traj, flag='minade')
                        error_recon_8 = self.error_single(pred_traj_recon_8[:, :, :-1, :], pred_traj, flag='minade')
                        error_recon = torch.cat([error_recon_2.unsqueeze(dim=-1),error_recon_4.unsqueeze(dim=-1),
                                error_recon_8.unsqueeze(dim=-1)], dim=-1)
                        min_indices = torch.argmin(error_recon, dim=1)
                        gt_error = torch.zeros_like(error_recon).to(error_recon.device).to(error_recon.dtype)
                        gt_error.scatter_(1, min_indices.unsqueeze(1), 1)
                        gt_error = gt_error.unsqueeze(dim=0).expand(head_weights.shape[0],-1,-1)
                        output["gt_error"] = gt_error

                max_indices = torch.argmax(head_weights, dim=-1)
                head_weights = torch.zeros_like(head_weights).to(head_weights.device).to(head_weights.dtype)
                head_weights.scatter_(-1, max_indices.unsqueeze(-1), 1)


                pred_traj_recon_2f = pred_traj_recon_2[:, :, :-1, :].unsqueeze(2)
                pred_traj_recon_4f = pred_traj_recon_4[:, :, :-1, :].unsqueeze(2)
                pred_traj_recon_8f = pred_traj_recon_8[:, :, :-1, :].unsqueeze(2)

                pred_traj_recon_fusion = torch.cat([pred_traj_recon_2f, pred_traj_recon_4f, pred_traj_recon_8f], dim=2)
                ep1, ep2 = pred_traj_recon_fusion.shape[-2], pred_traj_recon_fusion.shape[-1]
                head_weights = head_weights.unsqueeze(dim=-1).unsqueeze(dim=-1)
                pred_traj_recon_fusion = (pred_traj_recon_fusion * head_weights.expand(-1, -1, -1, ep1, ep2)).sum(dim=2)
                output["recon_traj"] = pred_traj_recon_fusion

            output["encoder_traj"] = encoder_traj


        else:
            output = {"recon_traj": pred_traj_recon}


        if pred_traj is not None:
            # Loss calculation
            if self.config.get('extrapolation', True):
                out_len = 50
                error_displacement = (output["recon_traj"][:, :, :out_len, :] - pred_traj[:, :out_len, :].unsqueeze(dim=0)).norm(p=2, dim=-1)
                output["loss_euclidean_ade"] = error_displacement.mean(dim=-1).min(dim=0)[0].mean()
                output["loss_euclidean_fde"] = error_displacement[:, :, -1].min(dim=0)[0].mean()

                if self.config['use_rnn']:
                    error_displacement_v = (torch.diff(output["recon_traj"][:, :, :out_len, :], dim=-2) -
                                            torch.diff(pred_traj[:, :out_len, :].unsqueeze(dim=0), dim=-2)).norm(p=2, dim=-1)
                    output["loss_euclidean_ade_v"] = error_displacement_v.mean(dim=-1).min(dim=0)[0].mean()
                    output["loss_euclidean_fde_v"] = error_displacement_v[:, :, -1].min(dim=0)[0].mean()
            else:
                error_displacement = (output["recon_traj"] - pred_traj.unsqueeze(dim=0)).norm(p=2, dim=-1)
                output["loss_euclidean_ade"] = error_displacement.mean(dim=-1).min(dim=0)[0].mean()
                output["loss_euclidean_fde"] = error_displacement[:, :, -1].min(dim=0)[0].mean()

                if self.config['use_rnn']:
                    error_displacement_v = (torch.diff(output["recon_traj"], dim=-2) -
                                            torch.diff(pred_traj.unsqueeze(dim=0), dim=-2)).norm(p=2, dim=-1)
                    output["loss_euclidean_ade_v"] = error_displacement_v.mean(dim=-1).min(dim=0)[0].mean()
                    output["loss_euclidean_fde_v"] = error_displacement_v[:, :, -1].min(dim=0)[0].mean()

        return output

# class G2LTraj(nn.Module)(based on autobot):
class G2LTraj(BaseModel):
    '''
    Based on AutoBot-Ego Class.
    '''

    def __init__(self, config, k_attr=2, map_attr=2):

        super(G2LTraj, self).__init__(config)

        self.config = config
        init_ = lambda m: init(m, nn.init.xavier_normal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))
        self.T = config['future_len']
        self.past = config['past_len']
        self.fisher_information = None
        self.map_attr = map_attr
        self.k_attr = k_attr
        self.d_k = config['hidden_size']
        self.c = config['num_modes']

        self.L_enc = config['num_encoder_layers']
        self.dropout = config['dropout']
        self.num_heads = config['tx_num_heads']
        self.L_dec = config['num_decoder_layers']
        self.tx_hidden_size = config['tx_hidden_size']

        # INPUT ENCODERS
        self.agents_dynamic_encoder = nn.Sequential(init_(nn.Linear(self.k_attr, self.d_k)))

        # ============================== AutoBot-Ego ENCODER ==============================
        self.social_attn_layers = []
        self.temporal_attn_layers = []
        for _ in range(self.L_enc):
            tx_encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_k, nhead=self.num_heads, dropout=self.dropout,
                                                          dim_feedforward=self.tx_hidden_size)
            self.social_attn_layers.append(nn.TransformerEncoder(tx_encoder_layer, num_layers=1))

            tx_encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_k, nhead=self.num_heads, dropout=self.dropout,
                                                          dim_feedforward=self.tx_hidden_size)
            self.temporal_attn_layers.append(nn.TransformerEncoder(tx_encoder_layer, num_layers=1))

        self.temporal_attn_layers = nn.ModuleList(self.temporal_attn_layers)
        self.social_attn_layers = nn.ModuleList(self.social_attn_layers)

        # ============================== MAP ENCODER ==========================
        self.map_encoder = MapEncoderPts(d_k=self.d_k, map_attr=self.map_attr, dropout=self.dropout)
        self.map_attn_layers = nn.MultiheadAttention(self.d_k, num_heads=self.num_heads, dropout=0.3)

        # ============================== AutoBot-Ego DECODER ==============================
        self.Q = nn.Parameter(torch.Tensor(self.T, 1, self.c, self.d_k), requires_grad=True)
        nn.init.xavier_uniform_(self.Q)

        self.tx_decoder = []
        for _ in range(self.L_dec):
            self.tx_decoder.append(nn.TransformerDecoderLayer(d_model=self.d_k, nhead=self.num_heads,
                                                              dropout=self.dropout,
                                                              dim_feedforward=self.tx_hidden_size))
        self.tx_decoder = nn.ModuleList(self.tx_decoder)

        # ============================== Positional encoder ==============================
        self.pos_encoder = PositionalEncoding(self.d_k, dropout=0.0, max_len=self.past)

        # ============================== OUTPUT MODEL ==============================
        self.output_model = OutputModel(d_k=self.d_k)

        # ============================== Mode Prob prediction (P(z|X_1:t)) ==============================
        self.P = nn.Parameter(torch.Tensor(self.c, 1, self.d_k), requires_grad=True)  # Appendix C.2.
        nn.init.xavier_uniform_(self.P)

        self.mode_map_attn = nn.MultiheadAttention(self.d_k, num_heads=self.num_heads)

        self.prob_decoder = nn.MultiheadAttention(self.d_k, num_heads=self.num_heads, dropout=self.dropout)
        self.prob_predictor = init_(nn.Linear(self.d_k, 1))

        self.criterion = Criterion(self.config)

        self.fisher_information = None
        self.optimal_params = None
        # ============================== G2LTraj ==============================
        self.g2l = EigenTrajectory(self.config)

    def generate_decoder_mask(self, seq_len, device):
        ''' For masking out the subsequent info. '''
        subsequent_mask = (torch.triu(torch.ones((seq_len, seq_len), device=device), diagonal=1)).bool()
        return subsequent_mask

    def process_observations(self, ego, agents):
        '''
        :param observations: (B, T, N+2, A+1) where N+2 is [ego, other_agents, env]
        :return: a tensor of only the agent dynamic states, active_agent masks and env masks.
        '''
        # ego stuff
        ego_tensor = ego[:, :, :self.k_attr]
        env_masks_orig = ego[:, :, -1]
        env_masks = (1.0 - env_masks_orig).to(torch.bool)
        env_masks = env_masks.unsqueeze(1).repeat(1, self.c, 1).view(ego.shape[0] * self.c, -1)

        # Agents stuff
        temp_masks = torch.cat((torch.ones_like(env_masks_orig.unsqueeze(-1)), agents[:, :, :, -1]), dim=-1)
        opps_masks = (1.0 - temp_masks).to(torch.bool)  # only for agents.
        opps_tensor = agents[:, :, :, :self.k_attr]  # only opponent states

        return ego_tensor, opps_tensor, opps_masks, env_masks

    def temporal_attn_fn(self, agents_emb, agent_masks, layer):
        '''
        :param agents_emb: (T, B, N, H)
        :param agent_masks: (B, T, N)
        :return: (T, B, N, H)
        '''
        T_obs = agents_emb.size(0)
        B = agent_masks.size(0)
        num_agents = agent_masks.size(2)
        temp_masks = agent_masks.permute(0, 2, 1).reshape(-1, T_obs)
        temp_masks[:, -1][temp_masks.sum(-1) == T_obs] = False  # Ensure that agent's that don't exist don't make NaN.
        agents_temp_emb = layer(self.pos_encoder(agents_emb.reshape(T_obs, B * (num_agents), -1)),
                                src_key_padding_mask=temp_masks)
        return agents_temp_emb.view(T_obs, B, num_agents, -1)

    def social_attn_fn(self, agents_emb, agent_masks, layer):
        '''
        :param agents_emb: (T, B, N, H)
        :param agent_masks: (B, T, N)
        :return: (T, B, N, H)
        '''
        T_obs, B, num_agents, dim = agents_emb.shape
        agents_emb = agents_emb.permute(2, 1, 0, 3).reshape(num_agents, B * T_obs, -1)
        agents_soc_emb = layer(agents_emb, src_key_padding_mask=agent_masks.view(-1, num_agents))
        agents_soc_emb = agents_soc_emb.view(num_agents, B, T_obs, -1).permute(2, 1, 0, 3)
        return agents_soc_emb

    def _forward(self, inputs):
        '''
        :param ego_in: [B, T_obs, k_attr+1] with last values being the existence mask.
        :param agents_in: [B, T_obs, M-1, k_attr+1] with last values being the existence mask.
        :param roads: [B, S, P, map_attr+1] representing the road network if self.use_map_lanes or
                      [B, 3, 128, 128] image representing the road network if self.use_map_img or
                      [B, 1, 1] if self.use_map_lanes and self.use_map_img are False.
        :return:
            pred_obs: shape [c, T, B, 5] c trajectories for the ego agents with every point being the params of
                                        Bivariate Gaussian distribution.
            mode_probs: shape [B, c] mode probability predictions P(z|X_{1:T_obs})
        '''
        ego_in, agents_in, roads = inputs['ego_in'], inputs['agents_in'], inputs['roads']

        B = ego_in.size(0)
        # Encode all input observations (k_attr --> d_k)
        ego_tensor, _agents_tensor, opps_masks, env_masks = self.process_observations(ego_in, agents_in)
        agents_tensor = torch.cat((ego_tensor.unsqueeze(2), _agents_tensor), dim=2)

        agents_emb = self.agents_dynamic_encoder(agents_tensor).permute(1, 0, 2, 3)
        # Process through AutoBot's encoder
        for i in range(self.L_enc):
            agents_emb = self.temporal_attn_fn(agents_emb, opps_masks, layer=self.temporal_attn_layers[i])
            agents_emb = self.social_attn_fn(agents_emb, opps_masks, layer=self.social_attn_layers[i])
        ego_soctemp_emb = agents_emb[:, :, 0]  # take ego-agent encodings only.

        orig_map_features, orig_road_segs_masks = self.map_encoder(roads, ego_soctemp_emb)
        map_features = orig_map_features.unsqueeze(2).repeat(1, 1, self.c, 1).view(-1, B * self.c, self.d_k)
        road_segs_masks = orig_road_segs_masks.unsqueeze(1).repeat(1, self.c, 1).view(B * self.c, -1)

        # Repeat the tensors for the number of modes for efficient forward pass.
        context = ego_soctemp_emb.unsqueeze(2).repeat(1, 1, self.c, 1)
        context = context.view(-1, B * self.c, self.d_k)

        # AutoBot-Ego Decoding
        out_seq = self.Q.repeat(1, B, 1, 1).view(self.T, B * self.c, -1)
        time_masks = self.generate_decoder_mask(seq_len=self.T, device=ego_in.device)
        for d in range(self.L_dec):
            ego_dec_emb_map = self.map_attn_layers(query=out_seq, key=map_features, value=map_features,
                                                   key_padding_mask=road_segs_masks)[0]
            out_seq = out_seq + ego_dec_emb_map
            out_seq = self.tx_decoder[d](out_seq, context, tgt_mask=time_masks, memory_key_padding_mask=env_masks)
        out_dists = self.output_model(out_seq).reshape(self.T, B, self.c, -1).permute(2, 0, 1, 3)

        # Mode prediction
        mode_params_emb = self.P.repeat(1, B, 1)
        mode_params_emb = self.prob_decoder(query=mode_params_emb, key=ego_soctemp_emb, value=ego_soctemp_emb)[0]

        mode_params_emb = self.mode_map_attn(query=mode_params_emb, key=orig_map_features, value=orig_map_features,
                                             key_padding_mask=orig_road_segs_masks)[0] + mode_params_emb
        mode_probs = F.softmax(self.prob_predictor(mode_params_emb).squeeze(-1), dim=0).transpose(0, 1)

        # return  [c, T, B, 5], [B, c]
        output = {}
        output['predicted_probability'] = mode_probs  # #[B, c]
        output['predicted_trajectory'] = out_dists.permute(2, 0, 1,
                                                           3)  # [c, T, B, 5] to [B, c, T, 5] to be able to parallelize code
        # output['scene_emb'] = mode_params_emb.transpose(0,1).reshape(B,-1)
        if len(np.argwhere(np.isnan(out_dists.detach().cpu().numpy()))) > 1:
            breakpoint()
        return output

    def forward(self, batch):
        model_input = {}
        inputs = batch['input_dict']
        agents_in, agents_mask, roads = inputs['obj_trajs'], inputs['obj_trajs_mask'], inputs['map_polylines']
        
        # Random mask out 'obj_trajs' to simulate missing witnin batch.
        if self.config['missing']:
            agents_in = random_mask(agents_in, k=self.missing_prop)
        
        ego_in = torch.gather(agents_in, 1, inputs['track_index_to_predict'].view(-1, 1, 1, 1).repeat(1, 1,
                                                                                                      *agents_in.shape[
                                                                                                       -2:])).squeeze(1)
        ego_mask = torch.gather(agents_mask, 1, inputs['track_index_to_predict'].view(-1, 1, 1).repeat(1, 1,
                                                                                                       agents_mask.shape[
                                                                                                           -1])).squeeze(
            1)
        agents_in = torch.cat([agents_in[..., :2], agents_mask.unsqueeze(-1)], dim=-1)
        agents_in = agents_in.transpose(1, 2)
        ego_in = torch.cat([ego_in[..., :2], ego_mask.unsqueeze(-1)], dim=-1)
        roads = torch.cat([inputs['map_polylines'][..., :2], inputs['map_polylines_mask'].unsqueeze(-1)], dim=-1)
        model_input['ego_in'] = ego_in
        model_input['agents_in'] = agents_in
        model_input['roads'] = roads
        output = self._forward(model_input)
        # g2l
        g2l_out = self.g2l(ego_in[..., :2], output['predicted_trajectory'][..., :2], inputs['center_gt_trajs'][..., :2])
        replace_predict_traj = g2l_out["recon_traj"].permute(1, 0, 2, 3)
        output['predicted_trajectory'][..., :2] = replace_predict_traj
        # yc
        if self.config.get('extrapolation', True):
            # out_len = 60
            # output['predicted_trajectory'] = output['predicted_trajectory'][:, :, :out_len, :]
            # batch['input_dict']['center_gt_trajs'] = batch['input_dict']['center_gt_trajs'][:, :out_len, :]
            # batch['input_dict']['center_gt_trajs_mask'] = batch['input_dict']['center_gt_trajs_mask'][:, :out_len]
            # batch['input_dict']['center_gt_final_valid_idx'] = torch.clamp(batch['input_dict']['center_gt_final_valid_idx'], max=out_len-1)
            # batch['input_dict']['center_obj_trajs_all_data'] = batch['input_dict']['center_obj_trajs_all_data'][:, self.past_T:self.past_T+out_len, :]
            # # *******************************
            ego_slice = ego_in[:, -11:, :2]
            ego_slice = torch.cat([ego_slice, output['predicted_trajectory'][:, 0, :10, :2]], dim=-2)
            # Adjust ego_slice so that the last coordinate is the origin
            last_coord = ego_slice[:, -1:, :2]  # Shape [batch, 1, 2]
            ego_slice = ego_slice - last_coord  # Subtract the last coordinate from all
            ego_in = torch.cat([ego_slice, ego_mask.unsqueeze(-1)], dim=-1)
            # update ego_in
            model_input['ego_in'] = ego_in
            model_input['agents_in'] = agents_in
            model_input['roads'] = roads
            output = self._forward(model_input)
            out_coord = batch['input_dict']['center_gt_trajs'][:, 10, :2].unsqueeze(1).unsqueeze(2)
            # Repeat out_coord along the sequence length dimension
            # out_coord = out_coord.repeat(1, 1, 60, 1)  # Shape: [batch, 1, seq_len, 2]
            # output['predicted_trajectory'][..., :2] = output['predicted_trajectory'][..., :2] + out_coord
            # #***********************************************************************************************
            out_len = 60
            output['predicted_trajectory'] = output['predicted_trajectory'][:, :, -out_len:, :]
            batch['input_dict']['center_gt_trajs'] = batch['input_dict']['center_gt_trajs'][:, -out_len:, :]
            batch['input_dict']['center_gt_trajs_mask'] = batch['input_dict']['center_gt_trajs_mask'][:, -out_len:]
            batch['input_dict']['center_gt_final_valid_idx'] = torch.clamp(batch['input_dict']['center_gt_final_valid_idx'], max=out_len-1)
            batch['input_dict']['center_obj_trajs_all_data'] = batch['input_dict']['center_obj_trajs_all_data'][:, -out_len:, :]
            # #
        
        loss = self.get_loss(batch, output, g2l_out)

        return output, loss

    def get_loss(self, batch, prediction, g2l_out):
        inputs = batch['input_dict']
        ground_truth = torch.cat([inputs['center_gt_trajs'][..., :2], inputs['center_gt_trajs_mask'].unsqueeze(-1)],
                                 dim=-1)
        loss = self.criterion(prediction, ground_truth, inputs['center_gt_final_valid_idx'])
        loss = loss  + g2l_out["loss_euclidean_ade"] + g2l_out["loss_euclidean_fde"]
        v2 = 0.1
        loss_v = g2l_out["loss_euclidean_ade_v"] + g2l_out["loss_euclidean_fde_v"]
        v3 = 1.0
        loss_h = (g2l_out["gt_error"] - g2l_out["head_weights"]).norm(p=2, dim=-1).mean()
        loss = loss + loss_v * v2 + loss_h * v3
        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.config['learning_rate'])
        return optimizer

        # optimizer = optim.Adam(self.parameters(), lr=self.config['learning_rate'], eps=0.0001)
        # scheduler = MultiStepLR(optimizer, milestones=self.config['learning_rate_sched'], gamma=0.5,
        #                         verbose=True)
        # return [optimizer], [scheduler]


class Criterion(nn.Module):
    def __init__(self, config):
        super(Criterion, self).__init__()
        self.config = config

    def forward(self, out, gt, center_gt_final_valid_idx):

        return self.nll_loss_multimodes(out, gt, center_gt_final_valid_idx)

    def get_BVG_distributions(self, pred):
        B = pred.size(0)
        T = pred.size(1)
        mu_x = pred[:, :, 0].unsqueeze(2)
        mu_y = pred[:, :, 1].unsqueeze(2)
        sigma_x = pred[:, :, 2]
        sigma_y = pred[:, :, 3]
        rho = pred[:, :, 4]

        cov = torch.zeros((B, T, 2, 2)).to(pred.device)
        cov[:, :, 0, 0] = sigma_x ** 2
        cov[:, :, 1, 1] = sigma_y ** 2
        cov[:, :, 0, 1] = rho * sigma_x * sigma_y
        cov[:, :, 1, 0] = rho * sigma_x * sigma_y

        biv_gauss_dist = MultivariateNormal(loc=torch.cat((mu_x, mu_y), dim=-1), covariance_matrix=cov)
        return biv_gauss_dist

    def get_Laplace_dist(self, pred):
        return Laplace(pred[:, :, :2], pred[:, :, 2:4])

    def nll_pytorch_dist(self, pred, data, mask, rtn_loss=True):
        # biv_gauss_dist = get_BVG_distributions(pred)
        biv_gauss_dist = self.get_Laplace_dist(pred)
        num_active_per_timestep = mask.sum()
        data_reshaped = data[:, :, :2]
        if rtn_loss:
            # return (-biv_gauss_dist.log_prob(data)).sum(1)  # Gauss
            return ((-biv_gauss_dist.log_prob(data_reshaped)).sum(-1) * mask).sum(1)  # Laplace
        else:
            # return (-biv_gauss_dist.log_prob(data)).sum(-1)  # Gauss
            # need to multiply by masks
            # return (-biv_gauss_dist.log_prob(data_reshaped)).sum(dim=(1, 2))  # Laplace
            return ((-biv_gauss_dist.log_prob(data_reshaped)).sum(dim=2) * mask).sum(1)  # Laplace

    def nll_loss_multimodes(self, output, data, center_gt_final_valid_idx):
        """NLL loss multimodes for training. MFP Loss function
        Args:
          pred: [K, T, B, 5]
          data: [B, T, 5]
          modes_pred: [B, K], prior prob over modes
          noise is optional
        """
        modes_pred = output['predicted_probability']
        pred = output['predicted_trajectory'].permute(1, 2, 0, 3)
        mask = data[..., -1]

        entropy_weight = self.config['entropy_weight']
        kl_weight = self.config['kl_weight']
        use_FDEADE_aux_loss = self.config['use_FDEADE_aux_loss']

        modes = len(pred)
        nSteps, batch_sz, dim = pred[0].shape

        # compute posterior probability based on predicted prior and likelihood of predicted trajectory.
        log_lik = np.zeros((batch_sz, modes))
        with torch.no_grad():
            for kk in range(modes):
                nll = self.nll_pytorch_dist(pred[kk].transpose(0, 1), data, mask, rtn_loss=False)
                log_lik[:, kk] = -nll.cpu().numpy()

        priors = modes_pred.detach().cpu().numpy()
        log_posterior_unnorm = log_lik + np.log(priors)
        log_posterior = log_posterior_unnorm - special.logsumexp(log_posterior_unnorm, axis=-1).reshape((batch_sz, -1))
        post_pr = np.exp(log_posterior)
        post_pr = torch.tensor(post_pr).float().to(data.device)

        # Compute loss.
        loss = 0.0
        for kk in range(modes):
            nll_k = self.nll_pytorch_dist(pred[kk].transpose(0, 1), data, mask, rtn_loss=True) * post_pr[:, kk]
            loss += nll_k.mean()

        # Adding entropy loss term to ensure that individual predictions do not try to cover multiple modes.
        entropy_vals = []
        for kk in range(modes):
            entropy_vals.append(self.get_BVG_distributions(pred[kk]).entropy())
        entropy_vals = torch.stack(entropy_vals).permute(2, 0, 1)
        entropy_loss = torch.mean((entropy_vals).sum(2).max(1)[0])
        loss += entropy_weight * entropy_loss

        # KL divergence between the prior and the posterior distributions.
        kl_loss_fn = torch.nn.KLDivLoss(reduction='batchmean')  # type: ignore
        kl_loss = kl_weight * kl_loss_fn(torch.log(modes_pred), post_pr)

        # compute ADE/FDE loss - L2 norms with between best predictions and GT.
        if use_FDEADE_aux_loss:
            adefde_loss = self.l2_loss_fde(pred, data, mask)
        else:
            adefde_loss = torch.tensor(0.0).to(data.device)

        # post_entropy
        final_loss = loss + kl_loss + adefde_loss

        return final_loss

    def l2_loss_fde(self, pred, data, mask):

        fde_loss = (torch.norm((pred[:, -1, :, :2].transpose(0, 1) - data[:, -1, :2].unsqueeze(1)), 2, dim=-1) * mask[:,
                                                                                                                 -1:])
        ade_loss = (torch.norm((pred[:, :, :, :2].transpose(1, 2) - data[:, :, :2].unsqueeze(0)), 2,
                               dim=-1) * mask.unsqueeze(0)).mean(dim=2).transpose(0, 1)
        loss, min_inds = (fde_loss + ade_loss).min(dim=1)
        return 100.0 * loss.mean()
