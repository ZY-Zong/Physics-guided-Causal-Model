import os
import pickle

import torch
import copy

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties

from PIL import Image

from utils.visualization import visualize_prediction

def load_data(load_path):
    '''
        Load data from load_path.
    '''
    with open(load_path, 'rb') as f:
        data = pickle.load(f)
    return data

def concatenate_images(images, rows, cols):
    # Determine individual image size
    width, height = images[0].size

    # Create a new image with the total size
    total_width = width * cols
    total_height = height * rows
    new_im = Image.new('RGB', (total_width, total_height))

    # Paste each image into the new image
    for i, image in enumerate(images):
        row = i // cols
        col = i % cols
        new_im.paste(image, (col * width, row * height))

    return new_im

def concatenate_varying(image_list, column_counts):
    if not image_list or not column_counts:
        return None

    # Assume all images have the same size, so we use the first one to calculate ratios
    original_width, original_height = image_list[0].size
    total_height = original_height * column_counts[0]  # Total height is based on the first column

    columns = []  # To store each column of images

    start_idx = 0  # Starting index for slicing image_list

    for count in column_counts:
        # Calculate new height for the current column, maintaining aspect ratio
        new_height = total_height // count
        scale_factor = new_height / original_height
        new_width = int(original_width * scale_factor)

        column_images = []
        for i in range(start_idx, start_idx + count):
            # Resize image proportionally
            resized_image = image_list[i].resize((new_width, new_height), Image.Resampling.LANCZOS)
            column_images.append(resized_image)

        # Update start index for the next batch of images
        start_idx += count

        # Create a column image by vertically stacking the resized images
        column = Image.new('RGB', (new_width, total_height))
        y_offset = 0
        for img in column_images:
            column.paste(img, (0, y_offset))
            y_offset += img.height

        columns.append(column)

    # Calculate the total width for the new image
    total_width = sum(column.width for column in columns)

    # Create the final image to concatenate all column images
    final_image = Image.new('RGB', (total_width, total_height))
    x_offset = 0
    for column in columns:
        final_image.paste(column, (x_offset, 0))
        x_offset += column.width

    return final_image

def _visualize_prediction_forall(models, save_path, draw_index=0, batch_idx=0, zoom_rate=1):
    '''
    Visualiztion slected data batch.
    '''
    def draw_line_with_mask(point1, point2, color, line_width=4, zorder=1):
        return ax.plot([point1[0], point2[0]], [point1[1], point2[1]], linewidth=line_width, color=color, alpha=1, zorder=zorder)

    def interpolate_color(start_color, end_color, t, total_t):
        # Start is green, end is blue
        return [(1 - t / total_t) * start + (t / total_t) * end for start, end in zip(start_color, end_color)]

    def draw_trajectory(trajectory, line_width, ego=False, history=False):
        line = None
        total_t = len(trajectory)
        # if trajectory.sum() != 0:
        #     print(trajectory)
        for t in range(total_t - 1):
            if ego:
                if not history: # ego's prediction
                # 草绿色渐变：从深绿到浅绿
                    start_color = (0, 0.5, 0)  # 深绿色
                    end_color = (0.56, 0.93, 0.56)  # 浅绿色
                else: # ego's history
                    start_color = (243./255., 228./255., 213./255.)  # 浅橙色
                    end_color = (236./255., 102./255., 73./255.)  # 深橙色
            else:
                if not history: # ego's prediction
                # 天蓝色渐变：从深蓝到浅蓝
                    start_color = (0, 0, 0.5)  # 深蓝色
                    end_color = (0.53, 0.81, 0.98)  # 浅蓝色
                    continue
                else: # ego's history
                    start_color = (243./255., 228./255., 213./255.)  # 浅橙色
                    end_color = (236./255., 102./255., 73./255.)  # 深橙色
                
                
            color = interpolate_color(start_color, end_color, t, total_t)
            if trajectory[t, 0] and trajectory[t + 1, 0]:
                if not ego and not history:
                    continue
                line, = draw_line_with_mask(trajectory[t], trajectory[t + 1], color=color, line_width=line_width, zorder=2)
        return line

    # def draw_vehicle(vehicle_xy, vehicle_heading):
    #     # Define rectangle parameters
    #     print(vehicle_heading)
    #     for idx, traj in enumerate(vehicle_xy):
    #         if traj.sum() != 0:
    #             # vehicle parameters
    #             width = 4
    #             height = 2
    #             x, y, vx, vy = vehicle_xy[idx][0], vehicle_xy[idx][1], vehicle_heading[idx][0], vehicle_heading[idx][1]
                
    #             # bottom-left coordinates
    #             x = x - width/2
    #             y = y - height/2
    #             # angle = np.rad2deg(np.arctan(vy/vx))   # Rotation angle in degrees
    #             angle = np.arctan2(vx, vy)

    #         # Create a Rectangle patch
    #         rect = patches.Rectangle((x, y), width, height, angle=angle, facecolor= (63./255., 86./255., 147./255.), alpha=0.5, edgecolor="black", zorder=3, linewidth=1)

    #         # Add the patch to the axes
    #         ax.add_patch(rect)

    def draw_vehicle(vehicle_xy, vehicle_heading):
        # Define rectangle parameters
        # print(vehicle_heading)
        for idx, traj in enumerate(vehicle_xy):
            if traj.sum() != 0 and idx==0:
                # vehicle parameters
                length = 3
                width = 1.5
                
                # position and speed of vehicle center
                x, y = vehicle_xy[idx][0], vehicle_xy[idx][1]
                vx, vy = vehicle_heading[idx][0], vehicle_heading[idx][1]

                # angle = np.rad2deg(np.arctan(vy/vx))   # Rotation angle in degrees
                angle = np.arctan2(vx, vy)
                
                # Create a Rectangle patch
                rect = plt.Rectangle((-length / 2, -width / 2), length, width, angle=angle,
                                     facecolor=(63./255., 86./255., 147./255.), edgecolor='black', zorder=3, linewidth=1)
                
                # # Implement transformation
                # t = ax.transData
                # rot = plt.matplotlib.transforms.Affine2D().rotate_around(0, 0, angle).translate(x, y) + t
                # rect.set_transform(rot)

                # Add the patch to the axes
                ax.add_patch(rect)


    def plot_objects(obj_xy, obj_lw, obj_heading, obj_type, obj_mask):
        # print(obj_xy[:10])
        # print(obj_lw[:10])
        # print(obj_heading[:10])
        print(obj_type)
        for i in range(len(obj_lw)):
            if obj_xy[i].sum() != 0:
                length, width = 3, 1.5
                
                if obj_type[i] == 0:
                    length, width = 1, 1
                if case_pkl==0 and case_draw==0 and obj_type[i] == 0:
                    length, width = 3, 1.5
                if case_pkl==1 and case_draw==1 and obj_type[i] == 0:
                    length, width = 3, 1.5
                if case_pkl==0 and case_draw==2 and obj_type[i] == 0:
                    length, width = 3, 1.5

                sin_angle, cos_angle = obj_heading[i]
                angle = np.arctan2(sin_angle, cos_angle)  # 转换为角度（弧度）

                x, y = obj_xy[i]

                rect = patches.Rectangle((-length / 2, -width / 2), length, width, angle=0, facecolor=(167./255., 216./255., 121./255.), edgecolor='black', linewidth=1, zorder=3)

                # 使用转换矩阵将矩形旋转并平移到对象的中心位置
                t = ax.transData
                # 先将矩形平移到中心位置，然后旋转
                rot = plt.matplotlib.transforms.Affine2D().rotate_around(0, 0, angle).translate(x, y) + t
                rect.set_transform(rot)

                ax.add_patch(rect)

    def find_nearest_traj(ground_truth, predictions):
        '''
        ground_truth: [32, 60, 4]
        predictions: [6, 60, 5]
        '''
        num_modes = predictions.shape[0]
        distance = (predictions[:, :, :2] - ground_truth[0, :, :2])
        distance = np.mean(np.abs(np.sum(distance, axis=1)), axis=1)
        nearest_mode_idxs = np.argmin(distance)

        return nearest_mode_idxs
    
    def decode_obj_trajs(obj_trajs):
        obj_trajs_xy = obj_trajs[..., :2]
        obj_lw = obj_trajs[..., -1, 3:5]
        obj_type_onehot = obj_trajs[..., -1, 6:9]
        obj_type = np.argmax(obj_type_onehot, axis=-1)
        obj_heading_encoding = obj_trajs[..., -1, 33:35]
        return obj_trajs_xy, obj_lw, obj_type, obj_heading_encoding

    def decode_map(map):
        map_xy = map[..., :2]
        map_type = map[...,0, 9:29]
        map_type = np.argmax(map_type, axis=-1)
        return map_xy, map_type

    # Load data
    colors = {
        'DODEFormer': (1.0, 0.0 ,0.0),
        'wayformer':  (0.4, 0.2, 0.1),
        'G2LTraj':    (0.6, 0.5, 0.9), # (0.82, 0.73, 0.42) top5
        'MTR':        (0.3, 0.3, 0.8),
        'autobot':    (0.2, 0.7, 0.7),
        'APE':        (0.5, 0.0, 0.5),
        }

    case_pkl, case_draw = batch_idx, draw_index
    pkl_file = f'batch_{case_pkl}.pkl'
    batch_data = {}
    
    for model in models:
        load_path = os.path.join('vis_data/nuscenes-test', model)
        batch_data[model] = load_data(os.path.join(load_path, pkl_file))
        
    # # Load model input
    # input_root = 'vis_data/model_input'
    # batch_model_input = load_data(os.path.join(input_root, pkl_file))
    # agents_in = batch_model_input['model_input']['agents_in'][draw_index].cpu().numpy()

    # Draw figures
    fig, ax = plt.subplots(figsize=(4, 4))
    # fig, ax = plt.subplots()

    input = batch_data['DODEFormer']['batch']['input_dict']
    map = input['map_polylines'][draw_index].cpu().numpy()
    map_mask = input['map_polylines_mask'][draw_index].cpu().numpy()
    past_traj = input['obj_trajs'][draw_index].cpu().numpy()  # past object trajectories [32, 21, 39]
    past_traj_mask = input['obj_trajs_mask'][draw_index].cpu().numpy()
    future_traj = input['obj_trajs_future_state'][draw_index].cpu().numpy() #(x, y, vx, vy)
    future_traj_mask = input['obj_trajs_future_mask'][draw_index].cpu().numpy()
    
    obj_trajs_xy, obj_lw, obj_type, obj_heading = decode_obj_trajs(past_traj)
    # all_traj = np.concatenate([obj_trajs_xy, future_traj[...,:2]], axis=-2) # past and future
    ground_truth = future_traj[...,:2]
    tracks = input['track_index_to_predict'][draw_index].cpu().numpy()
    
    # Draw other agents
    plot_objects(obj_trajs_xy[:,-1], obj_lw, obj_heading, obj_type, past_traj_mask[:,-1])

    line_gt = []
    line_hist = []
    for i in range(past_traj.shape[0]):
        if i == tracks:
            ego = True
        else:
            ego = False
        # Draw ground truth of predictions for vehicles
        line = draw_trajectory(ground_truth[i], line_width=2*zoom_rate, ego=ego, history=False)
        if line != None:
            line_gt.append(line)
            
        # Draw history trajectory for vehicles
        line = draw_trajectory(obj_trajs_xy[i], line_width=2*zoom_rate, ego=ego, history=True)
        if line != None:
            line_hist.append(line)
    
    # Draw maps
    map_xy, map_type = decode_map(map)
    for indx, type in enumerate(map_type):
        lane = map_xy[indx]
        if type == 0:
            continue
        if type in [1, 2, 3]:
            # Center line
            color = 'grey'
            linestyle = 'dotted'
            linewidth = 0.5
        else:
            # Border line
            color = 'black'
            linestyle = '-'
            linewidth = 1.5
        for i in range(len(lane) - 1):
            if lane[i, 0] and lane[i + 1, 0]:
                ax.plot([lane[i, 0], lane[i + 1, 0]], [lane[i, 1], lane[i + 1, 1]],
                        linewidth=linewidth, color=color, linestyle=linestyle, zorder=1)
    
    # Draw predictions
    lines_prediction = {}
    for model in models:
        prediction = batch_data[model]['prediction']
        pred_future_prob = prediction['predicted_probability'][draw_index].detach().cpu().numpy()
        pred_future_traj = prediction['predicted_trajectory'][draw_index].detach().cpu().numpy()
        future_traj = batch_data[model]['batch']['input_dict']['obj_trajs_future_state'][draw_index].cpu().numpy()

        # # Draw the nearest predicted trajectory
        # nearest_idx = find_nearest_traj(future_traj, pred_future_traj)
        # larges_prb_idx = np.argmax(pred_future_prob)
        # # print((nearest_idx, larges_prb_idx))
        # nearest_traj = pred_future_traj[nearest_idx]
        
        # line_pred = None
        # for i in range(len(nearest_traj) - 1):
        #     line_pred = draw_line_with_mask(nearest_traj[i], nearest_traj[i + 1], color=colors[model], line_width=0.8*zoom_rate, zorder=4)
        # lines_prediction[model] = line_pred

        
        # Draw all modes of predicted trajectory
        for idx, traj in enumerate(pred_future_traj):
            color = (1, 0, 0)
            for i in range(len(traj) - 1):
                line_pred = draw_line_with_mask(traj[i], traj[i + 1], color=colors[model], line_width=0.8*zoom_rate, zorder=4)
            lines_prediction[model] = line_pred

    # Draw ego vehicles
    ego_xy = future_traj[:, 0, :2] # [32, 2]
    ego_heading = future_traj[:, 0, -2:] # [32, 2]
    draw_vehicle(ego_xy, ego_heading)

    # Set axis and visualize range
    ax.grid(False)
    vis_range = 20
    ax.set_aspect('equal')
    
    # X axis - border
    ax.spines['left'].set_visible(True)
    ax.set_xticks([])
    
    # Y axis - border
    ax.spines['bottom'].set_visible(True)
    ax.set_yticks([])
    
    # visualization range
    fig_start_x, fig_start_y = -15, -18
    fig_width, fig_height = 50, 36
    ax.set_xlim(fig_start_x, fig_start_x+fig_width)
    ax.set_ylim(fig_start_y, fig_start_y+fig_height)
    
    # Legend
    font_prop = FontProperties(fname='./vis_data/Times_New_Roman.ttf')
    font_prop_with_size = copy.copy(font_prop)
    font_prop_with_size.set_size(20)
    ax.legend(
        [line_gt[0], line_hist[0],
         lines_prediction['G2LTraj'][0],
         lines_prediction['wayformer'][0],
        #  lines_prediction['MTR'][0],
        #  lines_prediction['autobot'][0],
         lines_prediction['DODEFormer'][0]
         ],
        ['ground truth','history',
         'G2LTraj',
         'wayformer',
        #  'MTR',
        #  'autobot',
         'ours'],
        loc="upper center",
        # fontsize=200,
        ncol=7,
        prop=font_prop_with_size,
        bbox_to_anchor=(-0.6, 1.02, 2.4, 0.15),  # (x0, y0, width, height)
        # mode="expand",
    ).set_visible(False)

    # Save figs
    # filename = f'vis_pkl{batch_idx}_{draw_index}.png'
    save_file = save_path
    plt.savefig(save_file, dpi=300)
    print(f'Save visualization at: {save_file}')


if __name__ == '__main__':
    '''
    Select records: seed 42 in cpu data
                      pkl_idx, draw_index, start_x, start_y, x_length, y_length
        Left turn 1:
        Left turn 2:  2,   1
        Right turn 1: 7,   1, -20, -18
        Right turn 2: 62,  1, -20, -18
        Straight 1:   29,  0, -10, -18
        Straight 2:   54,  0 
        Straight 3:   36,  1, -16, -20
    
    Selected scenario parameters:
        0,   0,  -9, -18, 50, 40 *
        0,   1,  -6, -18, 50, 40 *
        1,   0,  -4, -18, 58, 40 *
        1,   1,  -6, -18, 50, 40 *
        62,  1, -20, -18, 50, 40
        7,   1, -20, -18, 50, 40
        8,   1, -15, -18, 50, 40
        10,  1, -15, -8
        19,  0, -15, -8
        0,   2, -15, -18
    '''
    vis_cases = np.array([
        [16,  0], #
        [2,   1],
        [7,   1],
        [62,  1],
        [29,  0],
        [54,  0],
        [36,  1]
    ])
    
    case_pkl, case_draw = 0, 2
    # models = ['wayformer', 'G2LTraj', 'MTR', 'autobot','DODEFormer'] #top5
    models = ['wayformer', 'G2LTraj', 'DODEFormer'] #top3
    load_root = 'vis_data/final'
    save_root = 'vis_fig/final_square'
    save_path = os.path.join(save_root, f'joint_vis_pkl{case_pkl}_{case_draw}.png')

    # fig = plt.figure(1)
    # ax1 = fig.add_subplot(2, 2, 1)
    # ax2 = fig.add_subplot(2, 2, 2)
    # ax3 = fig.add_subplot(2, 2, 3)
    # ax4 = fig.add_subplot(2, 2, 4)
    # visualize
    _visualize_prediction_forall(models, save_path, draw_index=case_draw, batch_idx=case_pkl, zoom_rate=3)
    
    ## Visualize all for reference
    # for case_pkl in range(62):
    #     for case_draw in range(2):
    #         save_path = os.path.join(save_root, f'joint_vis_pkl{case_pkl}_{case_draw}.png')
    #         _visualize_prediction_forall(models, save_path, draw_index=case_draw, batch_idx=case_pkl, zoom_rate=1)
