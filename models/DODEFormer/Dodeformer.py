import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from models.base_model.base_model import BaseModel
from .Dodeformer_utils import PerceiverEncoder, PerceiverDecoder, TrainableQueryProvider
from ..utils import random_mask, mse_loss, compute_kl, reparameterize


def init(module, weight_init, bias_init, gain=1):
    '''
    This function provides weight and bias initializations for linear layers.
    '''
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


class Dodeformer(BaseModel):
    '''
    Wayformer Class with physics-guided Neural ODE query.
    '''

    def __init__(self, config):
        super(Dodeformer, self).__init__(config)
        self.config = config
        init_ = lambda m: init(m, nn.init.xavier_normal_, lambda x: nn.init.constant_(x, 0), np.sqrt(2))
        self.fisher_information = None
        self.map_attr = config['num_map_feature']
        self.k_attr = config['num_agent_feature']
        self.d_k = config['hidden_size']
        self._M = config['max_num_agents']  # num agents without the ego-agent
        self.c = config['num_modes']
        self.T = config['future_len']
        self.L_enc = config['num_encoder_layers']
        self.dropout = config['dropout']
        self.num_heads = config['tx_num_heads']
        self.L_dec = config['num_decoder_layers']
        self.tx_hidden_size = config['tx_hidden_size']
        self.use_map_img = config['use_map_image']
        self.use_map_lanes = config['use_map_lanes']
        self.past_T = config['past_len']
        self.max_points_per_lane = config['max_points_per_lane']
        self.max_num_roads = config['max_num_roads']
        self.num_queries_enc = config['num_queries_enc']
        self.num_queries_dec = config['num_queries_dec']
        
        # Other parameters
        self.missing = config['missing']
        self.missing_prop = config['missing_prop']
        self.original_input_dim = config['original_input_dim'] # 10: [x,y,z,l,w,h,heading,vx,vy], mask
        self.rnn_layers = config['rnn_layers']
        self.ode_dim = config['ode_dim']
        self.rnn_dropout = config['rnn_dropout']
        self.ode_method = config['ode_method']
        self.in_percent = config['invariant_percent']
        self.alpha = config['alpha']
        # self.road_pts_lin = nn.Sequential(init_(nn.Linear(self.map_attr, self.d_k)))
        self.road_pts_lin = nn.Sequential(
                                nn.Linear(self.map_attr, self.d_k),
                                nn.ReLU(),
                                nn.Linear(self.d_k, 2*self.d_k),
                            )
        
        # self.road_inraviant_pts_lin = nn.Sequential(init_(nn.Linear(int(self.in_percent * self.d_k), self.d_k)))
        
        # INPUT ENCODERS
        self.agents_dynamic_encoder = nn.Sequential(init_(nn.Linear(self.k_attr, self.d_k)))
        self.perceiver_encoder = PerceiverEncoder(self.num_queries_enc, self.d_k,
                                            num_cross_attention_qk_channels=self.d_k,
                                            num_cross_attention_v_channels=self.d_k,
                                            num_self_attention_qk_channels=self.d_k,
                                            num_self_attention_v_channels=self.d_k)
        output_query_provider = TrainableQueryProvider(
            num_queries=config['num_queries_dec'],
            num_query_channels=self.d_k,
            init_scale=0.1,
        )

        self.agents_positional_embedding = nn.parameter.Parameter(
            torch.zeros((1, 1, (self._M + 1), self.d_k)),
            requires_grad=True
        )

        self.temporal_positional_embedding = nn.parameter.Parameter(
            torch.zeros((1, self.past_T, 1, self.d_k)),
            requires_grad=True
        )

        # self.map_positional_embedding = nn.parameter.Parameter(
        #     torch.zeros((1, self.max_points_per_lane * self.max_num_roads, self.d_k)), requires_grad=True
        # )

        self.perceiver_decoder = PerceiverDecoder(
            output_query_provider, self.d_k, self.rnn_layers, self.ode_dim, self.c,
            self.rnn_dropout, self.past_T, self.T, self.ode_method,
            num_cross_attention_layers=self.L_dec)

        self.prob_predictor = nn.Sequential(init_(nn.Linear(self.d_k, 1)))

        self.output_model = nn.Sequential(init_(nn.Linear(self.d_k, 5 * self.T)))

        self.selu = nn.SELU(inplace=True)

        self.criterion = Criterion(self.config)
        # self.criterion_multi_modes = Criterion_Multi_Modes(self.config)

        self.fisher_information = None
        self.optimal_params = None

    def process_observations(self, ego, agents):
        '''
        :param observations: (B, T, N+2, A+1) where N+2 is [ego, other_agents, env]
        :return: a tensor of only the agent dynamic states, active_agent masks and env masks.
        '''
        # ego stuff
        ego_tensor = ego[:, :, :self.k_attr]
        env_masks_orig = ego[:, :, -1]
        env_masks = (1.0 - env_masks_orig).to(torch.bool)
        env_masks = env_masks.unsqueeze(1).repeat(1, self.num_queries_dec, 1).view(ego.shape[0] * self.num_queries_dec,
                                                                                   -1)

        # Agents stuff
        temp_masks = torch.cat((torch.ones_like(env_masks_orig.unsqueeze(-1)), agents[:, :, :, -1]), dim=-1)
        opps_masks = (1.0 - temp_masks).to(torch.bool)  # only for agents.
        opps_tensor = agents[:, :, :, :self.k_attr]  # only opponent states

        return ego_tensor, opps_tensor, opps_masks, env_masks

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
        
        decoder_input, t, extrapolate = inputs['decoder_input'], inputs['t'], inputs['extrapolate']

        B = ego_in.size(0)
        num_agents = agents_in.shape[2] + 1
        # Encode all input observations (k_attr --> d_k)
        ego_tensor, _agents_tensor, opps_masks_agents, env_masks = self.process_observations(ego_in, agents_in)

        agents_tensor = torch.cat((ego_tensor.unsqueeze(2), _agents_tensor), dim=2)
        agents_emb = self.selu(self.agents_dynamic_encoder(agents_tensor))
        agents_emb = (agents_emb + self.agents_positional_embedding[:, :,
                                   :num_agents] + self.temporal_positional_embedding).view(B, -1, self.d_k)

        # Gaussian features
        road_pts_output = self.selu(self.road_pts_lin(roads[:, :self.max_num_roads, :, :self.map_attr]).view(B, -1, 2*self.d_k))
        mu = road_pts_output[:,:, :self.d_k]
        var = road_pts_output[:,:, self.d_k:]
        road_pts_feats = reparameterize(mu, var)
        # road_pts_feats = self.selu(self.road_pts_lin(roads[:, :self.max_num_roads, :, :self.map_attr]).view(B, -1, self.d_k))

        # Domain-variant features
        road_pts_feats_intervened = road_pts_feats.clone()
        F = road_pts_feats_intervened.shape[1]
        gaussian = torch.distributions.Normal(0, 1)
        D = int((1 - self.in_percent) * self.d_k) # environment invariant (negative) feature dimensions
        interventions = gaussian.sample([B, F, D])
        road_pts_feats_intervened[:,:,-D:] = interventions
        
        
        # # Ablation: Revoke domain-invariant features
        # road_pts_feats_revoked = road_pts_feats.clone()
        # F = road_pts_feats_revoked.shape[1]
        # D = int(self.in_percent * self.d_k) # environment invariant (negative) feature dimensions
        # road_pts_feats_revoked = road_pts_feats_revoked[:,:,:D] # invariant part only
        # road_pts_feats_revoked = self.road_inraviant_pts_lin(road_pts_feats_revoked)
        
        # Minimize mutual infomration between domain-varint and invariant parts:
        # loss_mutual = compute_kl(mu[:,:,:self.d_k-D], mu[:,:,-D:], var[:,:,:self.d_k-D], var[:,:,-D:])

        mixed_input_features = torch.concat([agents_emb, road_pts_feats], dim=1)
        mixed_input_features_intervened = torch.concat([agents_emb, road_pts_feats_intervened], dim=1)
        # mixed_input_features_intervened = torch.concat([agents_emb, road_pts_feats_revoked], dim=1)

        opps_masks_roads = (1.0 - roads[:, :self.max_num_roads, :, -1]).to(torch.bool)

        mixed_input_masks = torch.concat([opps_masks_agents.view(B, -1), opps_masks_roads.view(B, -1)], dim=1)

        # Process through Wayformer's encoder
        context = self.perceiver_encoder(mixed_input_features, mixed_input_masks)
        context_intervened = self.perceiver_encoder(mixed_input_features_intervened, mixed_input_masks)

        # Wayformer-Ego Decoding
        out_seq = self.perceiver_decoder(context, decoder_input, t[:,-self.T:], extrapolate) # [B, 6, 240]
        out_seq_intervened = self.perceiver_decoder(context_intervened, decoder_input, t[:,-self.T:], extrapolate) # [B, 6, 240]

        out_dists = self.output_model(out_seq[:, :self.c]).reshape(B, self.c, self.T, -1) # [B, 6, 60, 5]
        out_dists_intervened = self.output_model(out_seq_intervened[:, :self.c]).reshape(B, self.c, self.T, -1)

        # Mode prediction
        mode_probs = self.prob_predictor(out_seq[:, :self.c]).reshape(B, self.c)

        # return  [c, T, B, 5], [B, c]
        output = {}
        output['predicted_probability'] = mode_probs  # [B, c]
        output['predicted_trajectory'] = out_dists  # [B, c, T, 5]
        output['predicted_trajectory_intervened'] = out_dists_intervened  # [B, c, T, 5]
        output['scene_emb'] = out_seq[:, :self.num_queries_dec].reshape(B, -1)
        if len(np.argwhere(np.isnan(out_dists.detach().cpu().numpy()))) > 1:
            breakpoint()
        # return output, loss_mutual
        return output

    def forward(self, batch):
        model_input = {}
        inputs = batch['input_dict']
        agents_in, agents_mask, roads = inputs['obj_trajs'], inputs['obj_trajs_mask'], inputs['map_polylines']
        
        if self.missing:
            agents_in = random_mask(agents_in, k=self.missing_prop)
        
        ego_in = torch.gather(agents_in, 1, inputs['track_index_to_predict'].view(-1, 1, 1, 1).repeat(1, 1, *agents_in.shape[-2:])).squeeze(1)
        ego_mask = torch.gather(agents_mask, 1, inputs['track_index_to_predict'].view(-1, 1, 1).repeat(1, 1, agents_mask.shape[-1])).squeeze(1)
        agents_in = torch.cat([agents_in, agents_mask.unsqueeze(-1)], dim=-1)
        agents_in = agents_in.transpose(1, 2)
        ego_in = torch.cat([ego_in, ego_mask.unsqueeze(-1)], dim=-1)
        roads = torch.cat([inputs['map_polylines'], inputs['map_polylines_mask'].unsqueeze(-1)], dim=-1)
        model_input['ego_in'] = ego_in
        model_input['agents_in'] = agents_in
        model_input['roads'] = roads
        
        # yc
        batch_size = agents_mask.shape[0]
        t = torch.arange(0, (self.past_T + self.T) * 0.1, 0.1).to(agents_mask.device)
        t = t.unsqueeze(0).repeat(batch_size, 1)
        
        # NeuralODE input: [x,y,z,l,w,h,heading,vx,vy,mask] => [x,y,heading,v]
        x = inputs['center_obj_trajs_all_data'][..., 0].unsqueeze(-1) # [B,81,1]
        y = inputs['center_obj_trajs_all_data'][..., 1].unsqueeze(-1)
        heading = inputs['center_obj_trajs_all_data'][..., 6].unsqueeze(-1)
        vx = inputs['center_obj_trajs_all_data'][..., 7]
        vy = inputs['center_obj_trajs_all_data'][..., 8]
        v = torch.sqrt(torch.square(vx) + torch.square(vy)).unsqueeze(-1)
        decoder_input = torch.concat([x, y, heading, v], dim=-1)
        model_input['decoder_input'] = decoder_input # [B,81,4]
        model_input['t'] = t
        model_input['extrapolate'] = self.config.get('extrapolation')
        
        # output, loss_mutual = self._forward(model_input)
        output = self._forward(model_input)
        
        # 新增
        mk1 = inputs['center_obj_trajs_all_mask'][:, self.past_T:]
        gt2 = inputs['center_obj_trajs_all_data'][..., self.past_T:, :2]
        ground_truth_all = torch.cat([gt2, mk1.unsqueeze(-1)], dim=-1)
        ground_truth = torch.cat([inputs['center_gt_trajs'][..., :2], inputs['center_gt_trajs_mask'].unsqueeze(-1)],
                                 dim=-1)

        ## Calculate loss:
        # Prediction loss
        loss = self.criterion(output, ground_truth, inputs['center_gt_final_valid_idx'])
        
        # MSE loss
        loss_mse = mse_loss(output['predicted_trajectory'], output['predicted_trajectory_intervened'])
        # loss = loss + 0.5 * loss_mutual + 0.5 * loss_mse
        loss = loss + self.alpha * loss_mse
        
        # loss_multi_modes = self.criterion_multi_modes(output, ground_truth, inputs['center_gt_final_valid_idx'])
        
        output['dataset_name'] = inputs['dataset_name']
        output['predicted_probability'] = F.softmax(output['predicted_probability'], dim=-1)
        # return output, loss, loss_multi_modes
        # return output, loss, loss_multi_modes, model_input
        return output, loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.config['learning_rate'], eps=0.0001)
        
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.0002, steps_per_epoch=1, epochs=100, pct_start=0.2, div_factor=2.0, final_div_factor=10)

        return [optimizer], [scheduler]


class Criterion(nn.Module):
    def __init__(self, config):
        super(Criterion, self).__init__()
        self.config = config
        pass

    def forward(self, out, gt, center_gt_final_valid_idx):
        return self.nll_loss_gmm_direct(out['predicted_probability'], out['predicted_trajectory'], gt,
                                        center_gt_final_valid_idx)

    def nll_loss_gmm_direct(self, pred_scores, pred_trajs, gt_trajs, center_gt_final_valid_idx,
                            pre_nearest_mode_idxs=None,
                            timestamp_loss_weight=None, use_square_gmm=False, log_std_range=(-1.609, 5.0),
                            rho_limit=0.5):
        """
        GMM Loss for Motion Transformer (MTR): https://arxiv.org/abs/2209.13508
        Written by Shaoshuai Shi

        Args:
            pred_scores (batch_size, num_modes):
            pred_trajs (batch_size, num_modes, num_timestamps, 5 or 3)
            gt_trajs (batch_size, num_timestamps, 3):
            timestamp_loss_weight (num_timestamps):
        """
        if use_square_gmm:
            assert pred_trajs.shape[-1] == 3
        else:
            assert pred_trajs.shape[-1] == 5

        batch_size = pred_trajs.shape[0]

        gt_valid_mask = gt_trajs[..., -1]

        if pre_nearest_mode_idxs is not None:
            nearest_mode_idxs = pre_nearest_mode_idxs
        else:
            distance = (pred_trajs[:, :, :, 0:2] - gt_trajs[:, None, :, :2]).norm(dim=-1)
            distance = (distance * gt_valid_mask[:, None, :]).sum(dim=-1)

            nearest_mode_idxs = distance.argmin(dim=-1)
        nearest_mode_bs_idxs = torch.arange(batch_size).type_as(nearest_mode_idxs)  # (batch_size, 2)

        nearest_trajs = pred_trajs[nearest_mode_bs_idxs, nearest_mode_idxs]  # (batch_size, num_timestamps, 5)
        res_trajs = gt_trajs[..., :2] - nearest_trajs[:, :, 0:2]  # (batch_size, num_timestamps, 2)
        dx = res_trajs[:, :, 0]
        dy = res_trajs[:, :, 1]

        if use_square_gmm:
            log_std1 = log_std2 = torch.clip(nearest_trajs[:, :, 2], min=log_std_range[0], max=log_std_range[1])
            std1 = std2 = torch.exp(log_std1)  # (0.2m to 150m)
            rho = torch.zeros_like(log_std1)
        else:
            log_std1 = torch.clip(nearest_trajs[:, :, 2], min=log_std_range[0], max=log_std_range[1])
            log_std2 = torch.clip(nearest_trajs[:, :, 3], min=log_std_range[0], max=log_std_range[1])
            std1 = torch.exp(log_std1)  # (0.2m to 150m)
            std2 = torch.exp(log_std2)  # (0.2m to 150m)
            rho = torch.clip(nearest_trajs[:, :, 4], min=-rho_limit, max=rho_limit)

        gt_valid_mask = gt_valid_mask.type_as(pred_scores)
        if timestamp_loss_weight is not None:
            gt_valid_mask = gt_valid_mask * timestamp_loss_weight[None, :]

        # -log(a^-1 * e^b) = log(a) - b
        reg_gmm_log_coefficient = log_std1 + log_std2 + 0.5 * torch.log(1 - rho ** 2)  # (batch_size, num_timestamps)
        reg_gmm_exp = (0.5 * 1 / (1 - rho ** 2)) * (
                (dx ** 2) / (std1 ** 2) + (dy ** 2) / (std2 ** 2) - 2 * rho * dx * dy / (
                std1 * std2))  # (batch_size, num_timestamps)

        reg_loss = ((reg_gmm_log_coefficient + reg_gmm_exp) * gt_valid_mask).sum(dim=-1)

        loss_cls = (F.cross_entropy(input=pred_scores, target=nearest_mode_idxs, reduction='none'))

        if self.config['with_cls_loss']:
            return (reg_loss + loss_cls).mean()
        else:
            return reg_loss.mean()
    
    
class Criterion_Multi_Modes(nn.Module):
    def __init__(self, config):
        super(Criterion_Multi_Modes, self).__init__()
        self.config = config
        pass

    def forward(self, out, gt, center_gt_final_valid_idx):
        return self.nll_loss_gmm_direct(out['predicted_probability'], out['predicted_trajectory'], gt,
                                        center_gt_final_valid_idx)

    def nll_loss_gmm_direct(self, pred_scores, pred_trajs, gt_trajs, center_gt_final_valid_idx,
                            pre_nearest_mode_idxs=None,
                            timestamp_loss_weight=None, use_square_gmm=False, log_std_range=(-1.609, 5.0),
                            rho_limit=0.5):
        if use_square_gmm:
            assert pred_trajs.shape[-1] == 3
        else:
            assert pred_trajs.shape[-1] == 5

        batch_size = pred_trajs.shape[0]

        gt_valid_mask = gt_trajs[..., -1]

        # For all mode of trajectory, get their loss
        num_modes = pred_trajs.size(1)
        batch_size = pred_trajs.size(0)
        losses = torch.empty(num_modes, requires_grad=False)
        
        for i in range(num_modes):
            nearest_mode_idxs = torch.full((batch_size,), i).to(pred_trajs.device)
            nearest_mode_bs_idxs = torch.arange(batch_size).type_as(nearest_mode_idxs)  # (batch_size, 2)
            nearest_trajs = pred_trajs[nearest_mode_bs_idxs, nearest_mode_idxs]
            
            res_trajs = gt_trajs[..., :2] - nearest_trajs[:, :, 0:2]  # (batch_size, num_timestamps, 2)
            dx = res_trajs[:, :, 0]
            dy = res_trajs[:, :, 1]

            if use_square_gmm:
                log_std1 = log_std2 = torch.clip(nearest_trajs[:, :, 2], min=log_std_range[0], max=log_std_range[1])
                std1 = std2 = torch.exp(log_std1)  # (0.2m to 150m)
                rho = torch.zeros_like(log_std1)
            else:
                log_std1 = torch.clip(nearest_trajs[:, :, 2], min=log_std_range[0], max=log_std_range[1])
                log_std2 = torch.clip(nearest_trajs[:, :, 3], min=log_std_range[0], max=log_std_range[1])
                std1 = torch.exp(log_std1)  # (0.2m to 150m)
                std2 = torch.exp(log_std2)  # (0.2m to 150m)
                rho = torch.clip(nearest_trajs[:, :, 4], min=-rho_limit, max=rho_limit)

            gt_valid_mask = gt_valid_mask.type_as(pred_scores)
            if timestamp_loss_weight is not None:
                gt_valid_mask = gt_valid_mask * timestamp_loss_weight[None, :]
            
            # -log(a^-1 * e^b) = log(a) - b
            reg_gmm_log_coefficient = log_std1 + log_std2 + 0.5 * torch.log(1 - rho ** 2)  # (batch_size, num_timestamps)
            reg_gmm_exp = (0.5 * 1 / (1 - rho ** 2)) * (
                    (dx ** 2) / (std1 ** 2) + (dy ** 2) / (std2 ** 2) - 2 * rho * dx * dy / (
                    std1 * std2))  # (batch_size, num_timestamps)

            reg_loss = ((reg_gmm_log_coefficient + reg_gmm_exp) * gt_valid_mask).sum(dim=-1)

            # No classificaion loss
            loss_cls = (F.cross_entropy(input=pred_scores, target=nearest_mode_idxs, reduction='none'))

            losses[i] = (reg_loss + loss_cls).mean()
        return losses