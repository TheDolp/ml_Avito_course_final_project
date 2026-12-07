"""Load locally produced, trusted model checkpoints without fitting."""
import json
from pathlib import Path
import numpy as np
from ctr.config import ModelConfig
from ctr.models import build_model


def load_model(directory: Path, result: dict, device='cpu'):
    cfg = ModelConfig(**result['model_config'])
    model = build_model(cfg.name, cfg)
    model.best_iteration = result['best_iteration']
    if cfg.name == 'xgboost':
        import xgboost as xgb
        model.booster = xgb.Booster(params={'device': device, 'nthread': 6})
        model.booster.load_model(directory / 'model.xgb.json')
        with np.load(directory / 'categories.npz', allow_pickle=False) as archive:
            model.categories = {c: archive[c] for c in archive.files}
    elif cfg.name == 'lightgbm':
        import lightgbm as lgb
        model.booster = lgb.Booster(model_file=str(directory / 'model.lgb.txt'))
    elif cfg.name == 'catboost':
        from catboost import CatBoostClassifier
        model.model = CatBoostClassifier()
        model.model.load_model(str(directory / 'model.cbm'))
    elif cfg.name == 'logreg':
        import joblib
        saved = joblib.load(directory / 'model.joblib')
        model.pipeline, model.levels, model.params = saved['pipeline'], saved['levels'], saved['params']
    elif cfg.name == 'column':
        saved = json.loads((directory / 'model.column.json').read_text())
        model.column, model.fill = saved['column'], saved['fill']
    elif cfg.name == 'neural':
        import torch
        saved = torch.load(directory / 'model.pt', map_location='cpu', weights_only=False)
        model.device = torch.device(device)
        model.params = saved['params']
        model.preprocessor.__dict__.update(saved['preprocessor'])
        model.net = model._build()
        model.net.load_state_dict(saved['state_dict'])
        model.net.eval()
    else:
        raise ValueError(f'Unsupported saved backend: {cfg.name}')
    return model
