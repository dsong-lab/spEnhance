import random
import numpy as np
import torch
from spenhance_model import spEnhance

def capture_rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all(state['torch_cuda'])

def load_training_checkpoint(path, device='cpu', rng_state=None, *, model_class=spEnhance):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = model_class(**checkpoint['hyper_parameters']).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    optimizer = model.configure_optimizers()
    states = checkpoint.get('optimizer_states', [])
    if len(states) != 1:
        raise ValueError('spEnhance resume requires exactly one saved Adam state')
    optimizer.load_state_dict(states[0])
    if rng_state is not None:
        restore_rng_state(rng_state)
    return (model, optimizer, checkpoint)
