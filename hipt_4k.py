from PIL import Image
from einops import rearrange
import torch
import torch.multiprocessing
from torchvision import transforms
from hipt_model_utils import get_vit256, get_vit4k, tensorbatch2im, eval_transforms
Image.MAX_IMAGE_PIXELS = None
torch.multiprocessing.set_sharing_strategy('file_system')

class HIPT_4K(torch.nn.Module):

    def __init__(self, model256_path=None, model4k_path=None, device256=torch.device('cuda:0'), device4k=torch.device('cuda:0')):
        super().__init__()
        self.model256 = get_vit256(pretrained_weights=model256_path, device=device256).to(device256)
        self.model4k = get_vit4k(pretrained_weights=model4k_path, device=device4k).to(device4k)
        self.device256 = device256
        self.device4k = device4k

    def forward(self, x):
        return self.forward_all(x)[0]

    def forward_all(self, x):
        features_cls256, features_sub256 = self.forward_all256(x)
        features_cls4k, features_sub4k = self.forward_all4k(features_cls256)
        return (features_cls4k, features_sub4k, features_sub256)

    def forward_all256(self, x):
        batch_256, w_256, h_256 = self.prepare_img_tensor(x)
        batch_256 = batch_256.unfold(2, 256, 256).unfold(3, 256, 256)
        batch_256 = rearrange(batch_256, 'b c p1 p2 w h -> (b p1 p2) c w h')
        features_cls256 = []
        features_sub256 = []
        for mini_bs in range(0, batch_256.shape[0], 256):
            minibatch_256 = batch_256[mini_bs:mini_bs + 256].to(self.device256, non_blocking=True)
            fea_all256 = self.model256.forward_all(minibatch_256).cpu()
            fea_cls256 = fea_all256[:, 0]
            fea_sub256 = fea_all256[:, 1:]
            features_cls256.append(fea_cls256)
            features_sub256.append(fea_sub256)
        features_cls256 = torch.vstack(features_cls256)
        features_sub256 = torch.vstack(features_sub256)
        features_cls256 = features_cls256.reshape(w_256, h_256, 384).transpose(0, 1).transpose(0, 2).unsqueeze(dim=0)
        features_sub256 = features_sub256.reshape(w_256, h_256, 16, 16, 384).permute(4, 0, 1, 2, 3).unsqueeze(dim=0)
        return (features_cls256, features_sub256)

    def forward_all4k(self, features_cls256):
        __, __, w_256, h_256 = features_cls256.shape
        features_cls256 = features_cls256.to(self.device4k, non_blocking=True)
        features_all4k = self.model4k.forward_all(features_cls256)
        features_cls4k = features_all4k[:, 0]
        features_sub4k = features_all4k[:, 1:]
        features_sub4k = features_sub4k.reshape(1, w_256, h_256, 192).permute(0, 3, 1, 2)
        return (features_cls4k, features_sub4k)

    def forward_asset_dict(self, x: torch.Tensor):
        batch_256, w_256, h_256 = self.prepare_img_tensor(x)
        batch_256 = batch_256.unfold(2, 256, 256).unfold(3, 256, 256)
        batch_256 = rearrange(batch_256, 'b c p1 p2 w h -> (b p1 p2) c w h')
        features_cls256 = []
        for mini_bs in range(0, batch_256.shape[0], 256):
            minibatch_256 = batch_256[mini_bs:mini_bs + 256].to(self.device256, non_blocking=True)
            features_cls256.append(self.model256(minibatch_256).detach().cpu())
        features_cls256 = torch.vstack(features_cls256)
        features_mean256 = features_cls256.mean(dim=0).unsqueeze(dim=0)
        features_grid256 = features_cls256.reshape(w_256, h_256, 384).transpose(0, 1).transpose(0, 2).unsqueeze(dim=0)
        features_grid256 = features_grid256.to(self.device4k, non_blocking=True)
        features_cls4k = self.model4k.forward(features_grid256).detach().cpu()
        features_mean256_cls4k = torch.cat([features_mean256, features_cls4k], dim=1)
        asset_dict = {'features_cls256': features_cls256.numpy(), 'features_mean256': features_mean256.numpy(), 'features_cls4k': features_cls4k.numpy(), 'features_mean256_cls4k': features_mean256_cls4k.numpy()}
        return asset_dict

    def _get_region_attention_scores(self, region, scale=1):
        x = eval_transforms()(region).unsqueeze(dim=0)
        batch_256, w_256, h_256 = self.prepare_img_tensor(x)
        batch_256 = batch_256.unfold(2, 256, 256).unfold(3, 256, 256)
        batch_256 = rearrange(batch_256, 'b c p1 p2 w h -> (b p1 p2) c w h')
        batch_256 = batch_256.to(self.device256, non_blocking=True)
        features_cls256 = self.model256(batch_256)
        attention_256 = self.model256.get_last_selfattention(batch_256)
        nh = attention_256.shape[1]
        attention_256 = attention_256[:, :, 0, 1:].reshape(256, nh, -1)
        attention_256 = attention_256.reshape(w_256 * h_256, nh, 16, 16)
        attention_256 = torch.nn.functional.interpolate(attention_256, scale_factor=int(16 / scale), mode='nearest').cpu().numpy()
        features_grid256 = features_cls256.reshape(w_256, h_256, 384).transpose(0, 1).transpose(0, 2).unsqueeze(dim=0)
        features_grid256 = features_grid256.to(self.device4k, non_blocking=True)
        attention_4k = self.model4k.get_last_selfattention(features_grid256)
        nh = attention_4k.shape[1]
        attention_4k = attention_4k[0, :, 0, 1:].reshape(nh, -1)
        attention_4k = attention_4k.reshape(nh, w_256, h_256)
        attention_4k = torch.nn.functional.interpolate(attention_4k.unsqueeze(0), scale_factor=int(256 / scale), mode='nearest')[0].cpu().numpy()
        if scale != 1:
            batch_256 = torch.nn.functional.interpolate(batch_256, scale_factor=1 / scale, mode='nearest')
        return (tensorbatch2im(batch_256), attention_256, attention_4k)

    def prepare_img_tensor(self, img: torch.Tensor, patch_size=256):
        make_divisble = lambda l, patch_size: l - l % patch_size
        b, c, w, h = img.shape
        load_size = (make_divisble(w, patch_size), make_divisble(h, patch_size))
        w_256, h_256 = (w // patch_size, h // patch_size)
        img_new = transforms.CenterCrop(load_size)(img)
        return (img_new, w_256, h_256)
