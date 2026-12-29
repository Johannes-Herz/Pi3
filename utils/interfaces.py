import math
import torch
import torch.nn.functional as F
import torchvision.transforms as tvf
import time

from typing import List, Optional, Tuple
from omegaconf import DictConfig
from PIL import Image

import rootutils
root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from pi3.models.pi3 import Pi3
from pi3.utils.geometry import se3_inverse


def load_images(filelist: List[str], PIXEL_LIMIT: int = 255000, new_width: Optional[int] = None, verbose: bool = False, patch: int = 14):
    """
    Loads images from a directory or video, resizes them to a uniform size,
    then converts and stacks them into a single [N, 3, H, W] PyTorch tensor.
    """
    sources = [] 
    
    # --- 1. Load image paths or video frames ---
    for img_path in filelist:
        try:
            sources.append(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Could not load image {img_path}: {e}")

    if not sources:
        print("No images found or loaded.")
        return torch.empty(0)

    if verbose:
        print(f"Found {len(sources)} images/frames. Processing...")

    # --- 2. Determine a uniform target size for all images based on the first image ---
    # This is necessary to ensure all tensors have the same dimensions for stacking.
    first_img = sources[0]
    W_orig, H_orig = first_img.size
    if new_width is None:
        scale = math.sqrt(PIXEL_LIMIT / (W_orig * H_orig)) if W_orig * H_orig > 0 else 1
        W_target, H_target = W_orig * scale, H_orig * scale
        k, m = round(W_target / patch), round(H_target / patch)
        while (k * patch) * (m * patch) > PIXEL_LIMIT:
            if k / m > W_target / H_target: k -= 1
            else: m -= 1
        TARGET_W, TARGET_H = max(1, k) * patch, max(1, m) * patch
    else:
        TARGET_W, TARGET_H = new_width, round(H_orig * (new_width / W_orig) / patch) * patch
    if verbose:
        print(f"All images will be resized to a uniform size: ({TARGET_W}, {TARGET_H})")

    # --- 3. Resize images and convert them to tensors in the [0, 1] range ---
    tensor_list = []
    # Define a transform to convert a PIL Image to a CxHxW tensor and normalize to [0,1]
    to_tensor_transform = tvf.ToTensor()
    
    for img_pil in sources:
        try:
            # Resize to the uniform target size
            resized_img = img_pil.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
            # Convert to tensor
            img_tensor = to_tensor_transform(resized_img)
            tensor_list.append(img_tensor)
        except Exception as e:
            print(f"Error processing an image: {e}")

    if not tensor_list:
        print("No images were successfully processed.")
        return torch.empty(0)

    # --- 4. Stack the list of tensors into a single [N, C, H, W] batch tensor ---
    return torch.stack(tensor_list, dim=0)


def is_pi4(model) -> bool:
    """Pi4 or an extended version of it (pi4x): same input and output."""
    return type(model).__name__ in ("Pi4", "Pi4BA")


def load_and_resize14(filelist: List[str], new_width: int, device: str, verbose: bool, patch: int = 14):
    imgs = load_images(filelist, new_width=new_width, verbose=verbose, patch=patch).to(device)

    ori_h, ori_w = imgs.shape[-2:]
    patch_h, patch_w = ori_h // patch, ori_w // patch
    # (N, 3, h, w) -> (1, N, 3, h_p, w_p)
    imgs = F.interpolate(imgs, (patch_h * patch, patch_w * patch), mode="bilinear", align_corners=False, antialias=True).unsqueeze(0)
    return imgs


def run_model(filelist: List[str], model, hydra_cfg: DictConfig):
    """Load images and run Pi3 or Pi4 (geometry only). Returns (pred, seconds).

    Pi4 needs H, W divisible by 16 and handles dtype/no-grad internally;
    Pi3 needs multiples of 14 and runs under autocast here.
    """
    patch = 16 if is_pi4(model) else 14
    imgs = load_and_resize14(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device,
                             verbose=hydra_cfg.verbose, patch=patch)
    if hydra_cfg.device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        if is_pi4(model):
            pred = model(imgs)  # no query_frame -> geometry only
        else:
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
                pred = model(imgs)
    if hydra_cfg.device == "cuda":
        torch.cuda.synchronize()
    return pred, time.time() - start


def conf_map(pred):
    """(N, H, W) confidence for Pi3 ('conf', [B,N,H,W,1]) or Pi4 ('confidence', [B,N,H,W])."""
    if "confidence" in pred:
        return pred["confidence"][0]
    return pred["conf"][0, ..., 0]


def infer_monodepth(file: str, model, hydra_cfg: DictConfig):
    pred, _ = run_model([file], model, hydra_cfg)
    depth_map = pred['local_points'][0, 0, ..., -1].detach()  # (h, w)
    return depth_map  # torch.Tensor


def infer_videodepth(filelist: str, model, hydra_cfg: DictConfig):
    pred, seconds = run_model(filelist, model, hydra_cfg)
    depth_map = pred['local_points'][0, ..., -1]  # (N, h, w)
    depth_conf = conf_map(pred)                   # (N, h, w)
    return seconds, depth_map.float(), depth_conf.float()


def infer_cameras_w2c(filelist: str, model, hydra_cfg: DictConfig):
    pred, _ = run_model(filelist, model, hydra_cfg)
    poses_c2w_all = pred['camera_poses'].float().cpu()
    extrinsics = se3_inverse(poses_c2w_all[0])
    return extrinsics, None


def infer_cameras_c2w(filelist: str, model, hydra_cfg: DictConfig):
    pred, _ = run_model(filelist, model, hydra_cfg)
    poses_c2w_all = pred['camera_poses'].float().cpu()
    return poses_c2w_all[0], None

def infer_mv_pointclouds(filelist: str, model, hydra_cfg: DictConfig, data_size: Tuple[int, int]):
    pred, _ = run_model(filelist, model, hydra_cfg)

    if "points" in pred:  # Pi3: global points in the first camera's frame
        global_points = pred['points'][0].float()  # (N, h, w, 3)
    else:                 # Pi4: lift local points with the predicted camera-to-world poses
        local = pred['local_points'][0].float()    # (N, h, w, 3), camera frame
        c2w = pred['camera_poses'][0].float()      # (N, 4, 4)
        global_points = torch.einsum('nij,nhwj->nhwi', c2w[:, :3, :3], local) + c2w[:, None, None, :3, 3]

    global_points = F.interpolate(
        global_points.permute(0, 3, 1, 2), data_size,
        mode="bilinear", align_corners=False, antialias=True
    ).permute(0, 2, 3, 1)  # align to gt

    return global_points.cpu().numpy()