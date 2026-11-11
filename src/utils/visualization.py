"""Grid (L, reference RGB, predicted RGB) saved for experiment review."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.data.color import normalized_lab_to_rgb


def save_examples(l, ab, predicted, output: str | Path, max_rows: int = 3):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_rows, len(l))
    fig, axes = plt.subplots(n, 3, figsize=(10, n * 3.3), squeeze=False)
    for i in range(n):
        src_l = l[i, 0].detach().cpu().numpy()
        src_ab = ab[i].detach().cpu().numpy()
        pred_ab = predicted[i].detach().cpu().numpy()
        images = [(src_l + 1) / 2,
                  normalized_lab_to_rgb(src_l[None], src_ab),
                  normalized_lab_to_rgb(src_l[None], pred_ab)]
        for j, pic in enumerate(images):
            axes[i, j].imshow(np.clip(pic, 0, 1), cmap='gray' if j == 0 else None,
                              vmin=0 if j == 0 else None, vmax=1 if j == 0 else None)
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(['L (gris)', 'Référence RGB', 'Prédiction RGB'][j])
    fig.tight_layout()
    fig.savefig(output, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return output
