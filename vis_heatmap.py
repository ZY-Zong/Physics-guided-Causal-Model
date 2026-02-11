import torch
import matplotlib.pyplot as plt
import numpy as np




# plt.figure(figsize=(10, 8))
# plt.imshow(attention_scores, cmap='viridis', aspect='auto')
# plt.colorbar(label='Attention Score')
# plt.title('Attention Scores for Layer {} and Head {}'.format(layer+1, head+1))
# plt.xlabel('Input Token Position')
# plt.ylabel('Input Token Position')
# plt.xticks(ticks=np.arange(len(tokenizer.tokenize(text))), labels=tokenizer.tokenize(text), rotation=90)
# plt.yticks(ticks=np.arange(len(tokenizer.tokenize(text))), labels=tokenizer.tokenize(text))
# plt.show()
# plt.savefig('./output_heatmap.png')


def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(5, 5),
                  cmap='Reds'):
    """Show heatmaps of matrices."""
    num_rows, num_cols, _, _ = matrices.shape
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6)
    plt.savefig('./vis_fig/heatmap/attention.png', dpi=300)
    
if __name__ == '__main__':
    # data size
    # torch.Size([9, 4, 6, 6])
    attn = torch.rand((9,4,6,6))
    show_heatmaps(attn, xlabel='x', ylabel='y')