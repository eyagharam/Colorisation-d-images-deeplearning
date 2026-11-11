"""Register a validated PyTorch generator in MLflow Model Registry, alias champion.

Use only AFTER final model selection, NOT to register smoke models as champion.
"""
import argparse
from pathlib import Path


def register(checkpoint: str, registered_name: str = 'coco-colorizer', alias: str = 'champion'):
    import mlflow
    import mlflow.pytorch
    from src.models.train import load_generator
    if 'smoke' in Path(checkpoint).name:
        raise ValueError('Refusing to register an experimental smoke checkpoint')
    model, meta = load_generator(checkpoint, 'cpu')
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    mlflow.set_experiment('colorization_registry')
    import torch
    input_example = torch.zeros(1, 1, int(meta['image_size']), int(meta['image_size']))
    with mlflow.start_run(run_name=f'register-{meta["model"]}'):
        mlflow.log_params({'architecture':meta['model'], 'size':meta['image_size']})
        info = mlflow.pytorch.log_model(model, name='generator', input_example=input_example.numpy())
        result = mlflow.register_model(info.model_uri, registered_name)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(registered_name, alias, result.version)
    return {'registered_name': registered_name, 'version': result.version, 'alias': alias}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--name', default='coco-colorizer')
    p.add_argument('--alias', default='champion')
    a=p.parse_args()
    print(register(a.checkpoint,a.name,a.alias))


if __name__=='__main__':
    main()
