import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
import cv2
from scipy.ndimage import gaussian_filter
import math
from statistics import mean
from PIL import Image

import os
import glob
import sys
from pathlib import Path
from tqdm import tqdm
import time

sys.path.insert(0, str(Path(__file__).parents[1]))
from basicsr.utils import tensor2img
from basicsr.utils.options import parse
from importlib import import_module


class VideoLoader(torch.utils.data.Dataset):
    def __init__(self, data_path, video):
        super().__init__()
        self.data_path = data_path
        self.in_files = sorted(glob.glob(data_path+ "/*.*"))
        self.len = len(self.in_files)
        print(f"> # of Frames in {video}: {len(self.in_files)}")
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.reverse = transforms.Compose([transforms.ToPILImage()])
        
        Img = Image.open(self.in_files[0])
        Img = np.array(Img)
        H, W, C = Img.shape
        
    def __len__(self):
        return self.len

    def __getitem__(self, index):
        img_in = Image.open(self.in_files[index])
        img_in = np.array(img_in)
        

        return (None, 
                self.transform(np.array(img_in)).type(torch.FloatTensor))


@torch.inference_mode()
def run_inference_patched(img_lq_prev,
                          img_lq_curr,
                          model, device,
                          tile,
                          tile_overlap,
                          prev_patch_dict_k=None, 
                          prev_patch_dict_v=None,
                          img_multiple_of = 8,
                          scale=1,
                          model_type='t0'):
    
    height, width = img_lq_curr.shape[2], img_lq_curr.shape[3]
    
    H,W = ((height+img_multiple_of)//img_multiple_of)*img_multiple_of, ((width+img_multiple_of)//img_multiple_of)*img_multiple_of
    padh = H-height if height%img_multiple_of!=0 else 0
    padw = W-width if width%img_multiple_of!=0 else 0

    img_lq_curr = torch.nn.functional.pad(img_lq_curr, (0, padw, 0, padh), 'reflect')
    img_lq_prev = torch.nn.functional.pad(img_lq_prev, (0, padw, 0, padh), 'reflect')
        
    # test the image tile by tile
    b, c, h, w = img_lq_curr.shape
    # if model_type == "SR":
    #     h,w = h*4,w*4

    tile = min(tile, h, w)
    assert tile % 8 == 0, "tile size should be multiple of 8"
    tile_overlap = tile_overlap

    stride = tile - tile_overlap
    h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    E = torch.zeros(b, c, h, w).type_as(img_lq_curr)
    W = torch.zeros_like(E)

    print(f"E: {E.shape}")
    print(f"W: {W.shape}")

    patch_dict_k = {}
    patch_dict_v = {}
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:

            in_patch_curr = img_lq_curr[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            in_patch_prev = img_lq_prev[..., h_idx:h_idx+tile, w_idx:w_idx+tile]

            # prepare for SR following EAVSR.
            if model_type == "SR":
                in_patch_prev = torch.nn.functional.interpolate(in_patch_prev, 
                                                                    scale_factor=1/4,
                                                                    mode="bicubic")
                in_patch_curr = torch.nn.functional.interpolate(in_patch_curr, 
                                                                    scale_factor=1/4, 
                                                                    mode="bicubic")

            
            x = torch.concat((in_patch_prev.unsqueeze(0), 
                              in_patch_curr.unsqueeze(0)), dim=1)
            x = x.to(device)

            if prev_patch_dict_k is not None and prev_patch_dict_v is not None:
                old_k_cache = [x.to(device) if x is not None else None for x in prev_patch_dict_k[f"{h_idx}-{w_idx}"]]
                old_v_cache = [x.to(device) if x is not None else None for x in prev_patch_dict_v[f"{h_idx}-{w_idx}"]]
            else:
                old_k_cache = None
                old_v_cache = None

            out_patch, k_c, v_c = model(x.float(),
                                        old_k_cache,
                                        old_v_cache)
            patch_dict_k[f"{h_idx}-{w_idx}"] = [x.detach().cpu() if x is not None else None for x in k_c]
            patch_dict_v[f"{h_idx}-{w_idx}"] = [x.detach().cpu() if x is not None else None for x in v_c]
            out_patch = out_patch.detach().to(E.device)
            out_patch_mask = torch.ones_like(out_patch)

            E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch)
            W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch_mask)
    
    restored = E.div_(W)
    restored = torch.clamp(restored, 0, 1)
    return restored, patch_dict_k, patch_dict_v

def load_model(path, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    print(f"> Loaded Model.")
    return model, device

def flatten(xss):
    return [x for xs in xss for x in xs]

def run_inference(video_name, test_loader, 
                  model, device,
                  model_name,
                  save_img, do_patched, 
                  image_out_path, tile, 
                  tile_overlap,
                  model_type):
    
    previous_frame = None

    k_cache, v_cache = None, None
    for ix in range(len(test_loader.dataset)):
        print(ix)
        current_frame = test_loader.dataset[ix][1]

        if previous_frame is None:
            previous_frame = current_frame
            
        c, h, w = current_frame.shape
        if do_patched:
            # do inference in patches, and concatenate before computing PSNR/SSIM.
            x2, k_cache, v_cache = run_inference_patched(
                                        previous_frame.unsqueeze(0),
                                        current_frame.unsqueeze(0),
                                        model, device, tile=tile, 
                                        tile_overlap=tile_overlap,
                                        prev_patch_dict_k=k_cache, 
                                        prev_patch_dict_v=v_cache,
                                        model_type=model_type)
        else:
            # superresolution
            if model_type == "SR":
                previous_frame = torch.nn.functional.interpolate(previous_frame, 
                                                                    scale_factor=1/4,
                                                                    mode="bicubic")
                current_frame = torch.nn.functional.interpolate(current_frame, 
                                                                    scale_factor=1/4, 
                                                                    mode="bicubic")
            # do inference on whole frame if the memory can be fit.
            x = torch.concat((previous_frame.unsqueeze(0),
                            current_frame.unsqueeze(0)), dim=0).to(device)
            with torch.inference_mode():
                x2, k_cache, v_cache = model(x.unsqueeze(0), k_cache, v_cache)
            x2 = torch.clamp(x2, 0, 1)

        x2 = x2.squeeze(0)
        x2 = x2[:, :h, :w]
        
        if save_img:
            fig, axs = plt.subplots(1, 2, figsize=(10,10))
            
            axs[0].imshow(current_frame.permute(1, 2, 0).detach().cpu().numpy())
            axs[1].imshow(x2.permute(1, 2, 0).detach().cpu().numpy())
            
            axs[0].set_title('Input')
            axs[1].set_title('Pred')

            plt.tight_layout()

            # Ensure the directory for the model exists
            base_path = image_out_path
            base_path = os.path.join(base_path, model_name)
            os.makedirs(base_path, exist_ok=True)
            base_path = os.path.join(base_path, video_name)
            os.makedirs(base_path, exist_ok=True)

            file_name = f"Frame_{ix+1}.png"  
            file_name_inp = os.path.join(base_path, f"Frame_{ix+1}_Input.png") 
            file_name_pred = os.path.join(base_path, f"Frame_{ix+1}_Pred.png")   
            
            save_path = os.path.join(base_path, file_name)
            plt.savefig(save_path, bbox_inches='tight')
            cv2.imwrite(file_name_pred, cv2.cvtColor((x2.permute(1, 2, 0).detach().cpu().numpy()*255).astype(np.uint8), cv2.COLOR_BGR2RGB))
            cv2.imwrite(file_name_inp, cv2.cvtColor((current_frame.permute(1, 2, 0).detach().cpu().numpy()*255).astype(np.uint8), cv2.COLOR_BGR2RGB))
            plt.close(fig)

        previous_frame = current_frame

    return None, None

def create_video_model(opt, model_type="t0"):
    module = import_module('basicsr.models.archs.desnow_arch')
    return module.make_model(opt)

def main(model_path,
         model_name,
         data_dir,
         config_file,
         tile,
         tile_overlap,
         save_image,
         model_type,
         do_pacthes,
         image_out_path,
         noise_sigma=50.0/255.0,
         sample=True,
         y_channel_PSNR=False):

    print(f"model_type: {model_type}")
    print(f"do_patches: {do_pacthes}")
    print(f"tile: {tile}")
    print(f"tile_overlap: {tile_overlap}")
    print(F"sample: {sample}")
    

    opt = parse(config_file, is_train=True)
    model = create_video_model(opt, model_type)

    model, device = load_model(model_path, model)
    videos = sorted(glob.glob(os.path.join(data_dir, '*')))

    for video in videos:
        video_name = video.split('/')[-1]
        if video_name:

            data = VideoLoader(video, video_name)

            test_loader = torch.utils.data.DataLoader(data,
                                                    batch_size=1,
                                                    num_workers=1,
                                                    shuffle=False)
            _, _ = run_inference(video_name,
                                test_loader,
                                model,
                                device,
                                model_name,
                                save_img=save_image,
                                do_patched=do_pacthes,
                                image_out_path=image_out_path,
                                tile=tile,
                                tile_overlap=tile_overlap,
                                model_type=model_type)

    return 0, 0


if __name__ == "__main__":
    st = time.time()

    # Desnowing (blind inference on a folder of video subfolders)
    config = "options/inference.yml"
    model_path = "weights/desnow_rvsd.pth"
    model_name = "desnow"
    default_data_dir = "./datasets/RVSD/test/snow"
    if not os.path.isdir(default_data_dir):
        default_data_dir = "./datasets/RVSD/test/blur"
    data_dir = os.environ.get("INPUT_ROOT", default_data_dir)
    print(model_name)
    _, _ = main(model_path=model_path,
                model_name=model_name,
                config_file=config,
                data_dir=data_dir,
                model_type="t0",
                save_image=True,
                image_out_path="outputs/blind/",
                do_pacthes=True,
                tile=384,
                tile_overlap=128)

    end = time.time()
    print(f"Completed in {end-st}s")
