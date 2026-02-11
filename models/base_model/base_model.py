import json
import os
import pickle
import time
import numpy as np
import pytorch_lightning as pl
import torch
import wandb

import datasets.common_utils as common_utils
import utils.visualization as visualization


class BaseModel(pl.LightningModule):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.pred_dicts = []

        if config.get('eval_nuscenes', False):
            self.init_nuscenes()

    def init_nuscenes(self):
        if self.config.get('eval_nuscenes', False):
            from nuscenes import NuScenes

            from nuscenes.eval.prediction.config import PredictionConfig

            from nuscenes.prediction import PredictHelper
            nusc = NuScenes(version='v1.0-trainval', dataroot=self.config['nuscenes_dataroot'])
            # nusc = NuScenes(version='v1.0-test', dataroot=self.config['nuscenes_dataroot'])

            # Prediction helper and configs:
            self.helper = PredictHelper(nusc)

            with open('models/base_model/nuscenes_config.json', 'r') as f:
                pred_config = json.load(f)
            self.pred_config5 = PredictionConfig.deserialize(pred_config, self.helper)
    # yc
    def forward(self, batch):
    # def forward(self, batch, extrapolate=False):
        """
        Forward pass for the model
        :param batch: input batch
        :return: prediction: {
                'predicted_probability': (batch_size,modes)),
                'predicted_trajectory': (batch_size,modes, future_len, 2)
                }
                loss (with gradient)
        """
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        # if self.config['model_name'] in ['causalode', 'wayformer', 'ODEWayformer', 'DODEFormer']:
        #     prediction, loss, loss_multi_modes = self.forward(batch) # causalode, wayformer test
        # else:
        #     prediction, loss = self.forward(batch)
        prediction, loss = self.forward(batch)
        self.compute_official_evaluation(batch, prediction)
        self.log_info(batch, batch_idx, prediction, status='train')
        # if self.config['model_name'] in ['causalode', 'wayformer', 'ODEWayformer', 'DODEFormer']:
        #     losses = loss_multi_modes.detach().cpu().numpy()
        #     self.log_train_loss(losses) # causalode, wayformer test
        return loss

    def validation_step(self, batch, batch_idx):
        # if self.config['model_name'] in ['causalode', 'wayformer', 'ODEWayformer', 'DODEFormer']:
        #     prediction, loss, l_placeholder, model_input = self.forward(batch) # causalode, wayformer test
        #     l_detached = l_placeholder.detach()
        # else:
        #     prediction, loss = self.forward(batch)

        # inference time start
        torch.cuda.synchronize()
        start = time.perf_counter()
        prediction, loss = self.forward(batch)
        torch.cuda.synchronize()
        infer_time = time.perf_counter() - start
        self.log('val/inference_time', infer_time,
                 on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        # inference time end
        self.compute_official_evaluation(batch, prediction)
        self.log_info(batch, batch_idx, prediction, status='val')
        # self.save_model_input(model_input, batch_idx, status='val')
        return loss

    def on_validation_epoch_end(self):
        if self.config.get('eval_waymo', False):
            metric_results, result_format_str = self.compute_metrics_waymo(self.pred_dicts)
            print(metric_results)
            print(result_format_str)

        elif self.config.get('eval_nuscenes', False):
            import os
            os.makedirs('submission', exist_ok=True)
            json.dump(self.pred_dicts, open(os.path.join('submission', "evalai_submission.json"), "w"))
            metric_results = self.compute_metrics_nuscenes(self.pred_dicts)
            print('\n', metric_results)
        self.pred_dicts = []

    def configure_optimizers(self):
        raise NotImplementedError

    def compute_metrics_nuscenes(self, pred_dicts):
        from nuscenes.eval.prediction.compute_metrics import compute_metrics
        metric_results = compute_metrics(pred_dicts, self.helper, self.pred_config5)
        return metric_results

    def compute_metrics_waymo(self, pred_dicts):
        from unitraj.models.base_model.waymo_eval import waymo_evaluation
        try:
            num_modes_for_eval = pred_dicts[0]['pred_trajs'].shape[0]
        except:
            num_modes_for_eval = 6
        metric_results, result_format_str = waymo_evaluation(pred_dicts=pred_dicts,
                                                             num_modes_for_eval=num_modes_for_eval)

        metric_result_str = '\n'
        for key in metric_results:
            metric_results[key] = metric_results[key]
            metric_result_str += '%s: %.4f \n' % (key, metric_results[key])
        metric_result_str += '\n'
        metric_result_str += result_format_str

        return metric_result_str, metric_results

    def compute_official_evaluation(self, batch_dict, prediction):
        if self.config.get('eval_waymo', False):

            input_dict = batch_dict['input_dict']
            pred_scores = prediction['predicted_probability']
            pred_trajs = prediction['predicted_trajectory']
            center_objects_world = input_dict['center_objects_world'].type_as(pred_trajs)
            num_center_objects, num_modes, num_timestamps, num_feat = pred_trajs.shape

            pred_trajs_world = common_utils.rotate_points_along_z_tensor(
                points=pred_trajs.reshape(num_center_objects, num_modes * num_timestamps, num_feat),
                angle=center_objects_world[:, 6].reshape(num_center_objects)
            ).reshape(num_center_objects, num_modes, num_timestamps, num_feat)
            pred_trajs_world[:, :, :, 0:2] += center_objects_world[:, None, None, 0:2] + input_dict['map_center'][:,
                                                                                         None, None, 0:2]

            pred_dict_list = []

            for bs_idx in range(batch_dict['batch_size']):
                single_pred_dict = {
                    'scenario_id': input_dict['scenario_id'][bs_idx],
                    'pred_trajs': pred_trajs_world[bs_idx, :, :, 0:2].cpu().numpy(),
                    'pred_scores': pred_scores[bs_idx, :].cpu().numpy(),
                    'object_id': input_dict['center_objects_id'][bs_idx],
                    'object_type': input_dict['center_objects_type'][bs_idx],
                    'gt_trajs': input_dict['center_gt_trajs_src'][bs_idx].cpu().numpy(),
                    'track_index_to_predict': input_dict['track_index_to_predict'][bs_idx].cpu().numpy()
                }
                pred_dict_list.append(single_pred_dict)

            assert len(pred_dict_list) == batch_dict['batch_size']

            self.pred_dicts += pred_dict_list

        elif self.config.get('eval_nuscenes', False):
            from nuscenes.eval.prediction.data_classes import Prediction
            input_dict = batch_dict['input_dict']
            pred_scores = prediction['predicted_probability']
            pred_trajs = prediction['predicted_trajectory']
            center_objects_world = input_dict['center_objects_world'].type_as(pred_trajs)

            num_center_objects, num_modes, num_timestamps, num_feat = pred_trajs.shape
            # assert num_feat == 7

            pred_trajs_world = common_utils.rotate_points_along_z_tensor(
                points=pred_trajs.reshape(num_center_objects, num_modes * num_timestamps, num_feat),
                angle=center_objects_world[:, 6].reshape(num_center_objects)
            ).reshape(num_center_objects, num_modes, num_timestamps, num_feat)
            pred_trajs_world[:, :, :, 0:2] += center_objects_world[:, None, None, 0:2] + input_dict['map_center'][:,
                                                                                         None, None, 0:2]
            pred_dict_list = []

            for bs_idx in range(batch_dict['batch_size']):
                single_pred_dict = {
                    'instance': input_dict['scenario_id'][bs_idx].split('_')[1],
                    'sample': input_dict['scenario_id'][bs_idx].split('_')[2],
                    'prediction': pred_trajs_world[bs_idx, :, 4::5, 0:2].cpu().numpy(),
                    'probabilities': pred_scores[bs_idx, :].cpu().numpy(),
                }

                pred_dict_list.append(
                    Prediction(instance=single_pred_dict["instance"], sample=single_pred_dict["sample"],
                               prediction=single_pred_dict["prediction"],
                               probabilities=single_pred_dict["probabilities"]).serialize())

            self.pred_dicts += pred_dict_list

    # Reference: https://github.com/NVlabs/trajdata/tree/main/src/trajdata/simulation/sim_stats.py
    def calc_stats(self, positions, heading, dt):
        """Calculate scene statistics for a simulated scene.

        Args:
            positions (Tensor): B x N x T x 2 tensor of agent positions (in world coordinates).
            heading (Tensor): B x N x T x 1 tensor of agent headings (in world coordinates).
            dt (float): The data's delta timestep.

        Returns:
            Dict[str, Tensor]: A mapping of value names to calcaulted values.
        """

        velocity = (
            torch.diff(
                positions,
                dim=2,
                prepend=positions[:,:, [0]] - (positions[:,:, [1]] - positions[:,:, [0]]),
            )
            / dt
        )
        velocity_norm = torch.linalg.vector_norm(velocity, dim=-1)

        accel = (
            torch.diff(
                velocity,
                dim=2,
                prepend=velocity[:,:, [0]] - (velocity[:,:, [1]] - velocity[:,:, [0]]),
            )
            / dt
        )
        accel_norm = torch.linalg.vector_norm(accel, dim=-1)

        # lon_acc = accel_norm * torch.cos(heading.squeeze(-1))
        # lat_acc = accel_norm * torch.sin(heading.squeeze(-1))

        jerk = (
            torch.diff(
                accel_norm,
                dim=2,
                prepend=accel_norm[:,:, [0]] - (accel_norm[:,:, [1]] - accel_norm[:,:, [0]]),
            )
            / dt
        )
        
        # return velocity_norm, lon_acc, lat_acc, jerk
        return velocity_norm, accel_norm, jerk

    def log_info(self, batch, batch_idx, prediction, status='train'):
        ## logging
        # Split based on dataset
        inputs = batch['input_dict']
        gt_traj = inputs['center_gt_trajs'].unsqueeze(1)  # .transpose(0, 1).unsqueeze(0)
        gt_traj_mask = inputs['center_gt_trajs_mask'].unsqueeze(1)
        center_gt_final_valid_idx = inputs['center_gt_final_valid_idx']

        predicted_traj = prediction['predicted_trajectory']
        predicted_prob = prediction['predicted_probability'].detach().cpu().numpy()

        # Calculate ADE losses
        ade_diff = torch.norm(predicted_traj[:, :, :, :2] - gt_traj[:, :, :, :2], 2, dim=-1)
        ade_losses = torch.sum(ade_diff * gt_traj_mask, dim=-1) / torch.sum(gt_traj_mask, dim=-1)
        ade_losses = ade_losses.cpu().detach().numpy() # [B, 6]
        minade = np.min(ade_losses, axis=1)
        # Calculate FDE losses
        bs, modes, future_len = ade_diff.shape
        center_gt_final_valid_idx = center_gt_final_valid_idx.view(-1, 1, 1).repeat(1, modes, 1).to(torch.int64)

        fde = torch.gather(ade_diff, -1, center_gt_final_valid_idx).cpu().detach().numpy().squeeze(-1)
        minfde = np.min(fde, axis=-1)

        best_fde_idx = np.argmin(fde, axis=-1)
        predicted_prob = predicted_prob[np.arange(bs), best_fde_idx]
        miss_rate = (minfde > 2.0)
        brier_fde = minfde + np.square(1 - predicted_prob)

        # Calculate Comfort losses
        gt_heading = inputs['center_obj_trajs_all_data'][:, :, 6]  # heading angle
        # print(inputs['center_obj_trajs_all_data'].shape)
        # print(inputs['center_gt_trajs'].shape)
        # print(prediction['predicted_trajectory'].shape)
        # print(inputs.keys())
        # print(gt_heading.shape)
        # input()
        
        gt_velocity, gt_acceleration, gt_jerk = self.calc_stats(gt_traj[:, :, :, :], gt_heading[..., None], dt=0.1)
        pred_velocity, pred_acceleration, pred_jerk = self.calc_stats(predicted_traj[:, :, :, :], gt_heading[..., None], dt=0.1)
        mae_loss_fn = torch.nn.L1Loss()  # Mean Absolute Error (MAE) loss
        velocity_mae = torch.abs(pred_velocity - gt_velocity)
        velocity_mae = torch.mean(velocity_mae, dim=-1)
        velocity_mae = velocity_mae.detach().cpu().numpy() # [B, 6]
        min_velocity_mae = np.min(velocity_mae, axis=1)
        acc_mae = torch.abs(pred_acceleration - gt_acceleration)
        acc_mae = torch.mean(acc_mae, dim=-1)
        acc_mae = acc_mae.detach().cpu().numpy() # [B, 6]
        min_acc_mae = np.min(acc_mae, axis=1)
        jerk_mae = torch.abs(pred_jerk - gt_jerk)
        jerk_mae = torch.mean(jerk_mae, dim=-1)
        jerk_mae = jerk_mae.detach().cpu().numpy() # [B, 6]
        min_jerk_mae = np.min(jerk_mae, axis=1)

        loss_dict = {
            'minADE6': minade,
            'minFDE6': minfde,
            'miss_rate': miss_rate.astype(np.float32),
            'brier_fde': brier_fde,
            'velocity_mae': min_velocity_mae,
            # 'lon_acc_mae': lon_acc_mae,
            # 'lat_acc_mae': lat_acc_mae,
            'acceleration': min_acc_mae,
            'jerk_mae': min_jerk_mae}

        important_metrics = list(loss_dict.keys())

        new_dict = {}
        dataset_names = inputs['dataset_name']
        unique_dataset_names = np.unique(dataset_names)
        for dataset_name in unique_dataset_names:
            batch_idx_for_this_dataset = np.argwhere([n == str(dataset_name) for n in dataset_names])[:, 0]
            for key in loss_dict.keys():
                new_dict[dataset_name + '/' + key] = loss_dict[key][batch_idx_for_this_dataset]

        # merge new_dict with log_dict
        loss_dict.update(new_dict)
        # loss_dict.update(avg_dict)

        if status == 'val' and self.config.get('eval', False):

            # Split scores based on trajectory type
            new_dict = {}
            trajectory_types = inputs["trajectory_type"].cpu().numpy()
            trajectory_correspondance = {0: "stationary", 1: "straight", 2: "straight_right",
                                         3: "straight_left", 4: "right_u_turn", 5: "right_turn",
                                         6: "left_u_turn", 7: "left_turn"}
            for traj_type in range(8):
                batch_idx_for_traj_type = np.where(trajectory_types == traj_type)[0]
                if len(batch_idx_for_traj_type) > 0:
                    for key in important_metrics:
                        new_dict["traj_type/" + trajectory_correspondance[traj_type] + "_" + key] = loss_dict[key][
                            batch_idx_for_traj_type]
            loss_dict.update(new_dict)

            # Split scores based on kalman_difficulty @6s
            new_dict = {}
            kalman_difficulties = inputs["kalman_difficulty"][:,
                                  -1].cpu().numpy()  # Last is difficulty at 6s (others are 2s and 4s)
            for kalman_bucket, (low, high) in {"easy": [0, 30], "medium": [30, 60], "hard": [60, 9999999]}.items():
                batch_idx_for_kalman_diff = \
                    np.where(np.logical_and(low <= kalman_difficulties, kalman_difficulties < high))[0]
                if len(batch_idx_for_kalman_diff) > 0:
                    for key in important_metrics:
                        new_dict["kalman/" + kalman_bucket + "_" + key] = loss_dict[key][batch_idx_for_kalman_diff]
            loss_dict.update(new_dict)

            new_dict = {}
            agent_types = [1, 2, 3]
            agent_type_dict = {1: "vehicle", 2: "pedestrian", 3: "bicycle"}
            for type in agent_types:
                batch_idx_for_type = np.where(inputs['center_objects_type'] == type)[0]
                if len(batch_idx_for_type) > 0:
                    for key in important_metrics:
                        new_dict["agent_types" + '/' + agent_type_dict[type] + "_" + key] = loss_dict[key][
                            batch_idx_for_type]
            # merge new_dict with log_dict
            loss_dict.update(new_dict)

        # Take mean for each key but store original length before (useful for aggregation)
        size_dict = {key: len(value) for key, value in loss_dict.items()}
        loss_dict = {key: np.mean(value) for key, value in loss_dict.items()}

        for k, v in loss_dict.items():
            self.log(status + "/" + k, v, on_step=False, on_epoch=True, sync_dist=True, batch_size=size_dict[k])

        # Report loss for each modes
        if status == 'train':
            for i in range(6):
                self.log("train" + "/" + "ADE_" + str(i), np.mean(ade_losses[:,i]), on_step=False, on_epoch=True, sync_dist=True, batch_size=ade_losses.shape[0])

        # Visualize: Warning! may consume too much memory
        # if status == 'val' and not self.config.debug:
        if status == 'val' and self.config.vis:
            # img = visualization.visualize_prediction(batch, prediction)
            # wandb.log({"prediction": [wandb.Image(img)]})
            
            # save trajectory predictions
            model_name = self.config.method.model_name
            save_dict = os.path.join('vis_data/nuscenes-test', model_name)
            os.makedirs(save_dict, exist_ok=True)

            save_path = os.path.join(save_dict, f'batch_{batch_idx}.pkl')
            with open(save_path, 'wb') as f:
                pickle.dump({'batch': batch, 'prediction': prediction}, f)
            img = visualization.visualize_prediction(batch, prediction)
            wandb.log({"prediction": [wandb.Image(img)]})
            
    def save_model_input(self, model_input, batch_idx, status='train'):
        if status == 'val':
            # save model input for visualization
            save_dict = os.path.join('vis_data/nuscenes-test', 'model_input')
            os.makedirs(save_dict, exist_ok=True)

            save_path = os.path.join(save_dict, f'batch_{batch_idx}.pkl')
            with open(save_path, 'wb') as f:
                pickle.dump({'model_input': model_input}, f)

    def log_train_loss(self, losses):
        for i in range(losses.shape[0]):
            self.log("train" + "/" + "loss_" + str(i), losses[i], on_step=False, on_epoch=True, sync_dist=True, batch_size=1)
