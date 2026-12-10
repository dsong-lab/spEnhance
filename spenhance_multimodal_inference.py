import os
import numpy as np
import torch
from tqdm import tqdm
from utils import save_pickle

def predict_single(model, x, y_range_transcript, y_range_protein):
    x = x.to(model.device) if isinstance(x, torch.Tensor) else torch.tensor(x, device=model.device)
    transcript_pred, protein_pred = model.predict_modalities(x)
    transcript_pred = transcript_pred.cpu().detach().numpy()
    protein_pred = protein_pred.cpu().detach().numpy()
    transcript_pred *= y_range_transcript[:, 1] - y_range_transcript[:, 0]
    transcript_pred += y_range_transcript[:, 0]
    protein_pred *= y_range_protein[:, 1] - y_range_protein[:, 0]
    protein_pred += y_range_protein[:, 0]
    return (transcript_pred, protein_pred)

def save_prediction_maps(prefix, run_name, subdir, names, maps):
    out_dir = os.path.join(prefix, f'Prediction_val_{run_name}', subdir, 'cnts-super')
    os.makedirs(out_dir, exist_ok=True)
    for idx, name in enumerate(names):
        value_map = maps[:, :, idx]
        save_pickle(value_map, os.path.join(out_dir, f'{name}.pickle'))

def predict(h, w, img_feature, model_list, transcript_names, protein_names, prefix, run_name, modality_label, y_range_transcript, y_range_protein, patch_size=7, stride=1, batch_size=8, device='cuda'):
    height, width, channels = img_feature.shape
    num_transcript = len(transcript_names)
    num_protein = len(protein_names)
    coords = [(i, j) for i in range(0, height - patch_size + 1, stride) for j in range(0, width - patch_size + 1, stride)]
    transcript_model_maps = []
    protein_model_maps = []
    for model_idx, model in enumerate(model_list):
        print(f'\nUsing model {model_idx + 1}/{len(model_list)}')
        transcript_sum = np.zeros((height, width, num_transcript), dtype=np.float32)
        transcript_weight = np.zeros((height, width, num_transcript), dtype=np.float32)
        protein_sum = np.zeros((height, width, num_protein), dtype=np.float32)
        protein_weight = np.zeros((height, width, num_protein), dtype=np.float32)
        model = model.to(device).eval()
        with torch.no_grad():
            pbar = tqdm(range(0, len(coords), batch_size), desc=f'Model {model_idx + 1}')
            for start in pbar:
                end = min(start + batch_size, len(coords))
                patches = np.stack([img_feature[i:i + patch_size, j:j + patch_size].reshape(-1, channels) for i, j in coords[start:end]])
                batch = torch.tensor(patches, dtype=torch.float32, device=device)
                pred_transcript, pred_protein = predict_single(model=model, x=batch, y_range_transcript=y_range_transcript, y_range_protein=y_range_protein)
                pred_transcript = pred_transcript.reshape(pred_transcript.shape[0], patch_size, patch_size, num_transcript)
                pred_protein = pred_protein.reshape(pred_protein.shape[0], patch_size, patch_size, num_protein)
                for local_idx, (i, j) in enumerate(coords[start:end]):
                    transcript_sum[i:i + patch_size, j:j + patch_size, :] += pred_transcript[local_idx]
                    transcript_weight[i:i + patch_size, j:j + patch_size, :] += 1
                    protein_sum[i:i + patch_size, j:j + patch_size, :] += pred_protein[local_idx]
                    protein_weight[i:i + patch_size, j:j + patch_size, :] += 1
        transcript_weight[transcript_weight == 0] = 1
        protein_weight[protein_weight == 0] = 1
        transcript_model_maps.append((transcript_sum / transcript_weight)[:h, :w, :])
        protein_model_maps.append((protein_sum / protein_weight)[:h, :w, :])
        print('Finished')
    save_prediction_maps(prefix, run_name, 'transcript', transcript_names, transcript_model_maps[0])
    save_prediction_maps(prefix, run_name, modality_label, protein_names, protein_model_maps[0])
