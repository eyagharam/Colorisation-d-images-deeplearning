"""Build training-only brightness reference, without touching validation/test images."""
import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from src.data.dataset import CocoLabDataset


def build_reference(manifest='data/processed/manifests/train.csv',
                    output='reports/data/train_reference_stats.json', sample=512):
    dataset=CocoLabDataset(manifest,size=128,augment=False,limit=sample)
    means=[]; stds=[]
    for l, _ in DataLoader(dataset,batch_size=8,num_workers=0):
        means.extend(((l.mean(dim=(1,2,3))+1)/2).numpy().tolist())
        stds.extend(((l.std(dim=(1,2,3)))/2).numpy().tolist())
    result={'n':len(means),'mean_brightness':float(np.mean(means)),
            'std_image_means':float(np.std(means,ddof=1)) if len(means)>1 else 0.0,
            'mean_image_std':float(np.mean(stds)),
            'source':'train manifest ONLY', 'note':'Heuristic rolling drift check; not formal statistical proof'}
    target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sample',type=int,default=512)
    p.add_argument('--output',default='reports/data/train_reference_stats.json')
    a=p.parse_args();print(build_reference(output=a.output,sample=a.sample))


if __name__=='__main__':main()
