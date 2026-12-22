from torch.utils import data as data
from basicsr.data.data_util import np2Tensor, resolve_dataset_dirs, pair_video_dirs
from basicsr.data.transforms import random_augmentation
import os
import glob, imageio
import numpy as np
import torch
import cv2, random

class VideoSuperImageDataset(data.Dataset):
    def __init__(self, args, phase):
        self.args = args
        self.name = args['name']
        self.phase = phase
        self.n_seq = args['n_sequence']
        print("n_seq:", self.n_seq)
        self.n_frames_video = []
        if self.phase == "train":
            self._set_filesystem(args['dir_data'], 
                                 self.phase)
        else:
            self._set_filesystem(args['datasets']['val']['dir_data'], 
                                 self.phase)

        self.images_gt, self.images_input = self._scan()
        self.num_video = len(self.images_gt)
        self.num_frame = sum(self.n_frames_video) - (self.n_seq - 1) * len(self.n_frames_video)
        print("Number of videos to load:", self.num_video)
        self.n_colors = args['n_colors']
        self.rgb_range = args['rgb_range']
        self.patch_size = args['patch_size']
        self.no_augment = args['no_augment']
        self.size_must_mode = args['size_must_mode']
    
    def _set_filesystem(self, dir_data, phase):
        print("Loading {} => {} DataSet".format(f"{phase}", self.name))
        paths = dir_data if isinstance(dir_data, list) else [dir_data]
        self.dir_gt = []
        self.apath = []
        self.dir_input = []
        for path in paths:
            gt_dir, input_dir = resolve_dataset_dirs(path)
            self.apath.append(path)
            self.dir_gt.append(gt_dir)
            self.dir_input.append(input_dir)

    def _scan(self):
        images_gt = []
        images_input = []
        for gt_root, input_root in zip(self.dir_gt, self.dir_input):
            for vid_gt_name, vid_input_name in pair_video_dirs(gt_root, input_root):
                gt_dir_names = sorted(glob.glob(os.path.join(vid_gt_name, '*')))
                input_dir_names = sorted(glob.glob(os.path.join(vid_input_name, '*')))
                if len(gt_dir_names) != len(input_dir_names):
                    raise ValueError(
                        f'Frame count mismatch: {vid_input_name} has '
                        f'{len(input_dir_names)} frames, {vid_gt_name} has '
                        f'{len(gt_dir_names)}')
                images_gt.append(gt_dir_names)
                images_input.append(input_dir_names)
                self.n_frames_video.append(len(gt_dir_names))
        return images_gt, images_input

    def _load(self, images_gt, images_input):
        data_input = []
        data_gt = []
        n_videos = len(images_gt)
        for idx in range(n_videos):
            if idx % 10 == 0:
                print("Loading video %d" % idx)
            gts = np.array([imageio.imread(hr_name) for hr_name in images_gt[idx]])
            inputs = np.array([imageio.imread(lr_name) for lr_name in images_input[idx]])
            data_input.append(inputs)
            data_gt.append(gts)
        return data_gt, data_input

    def __getitem__(self, idx):
        inputs, gts, filenames, filenames_prompts = self._load_file(idx)
        inputs_list = [inputs[i, :, :, :] for i in range(self.n_seq)]
        inputs_concat = np.concatenate(inputs_list, axis=2)
        gts_list = [gts[i, :, :, :] for i in range(self.n_seq)]
        gts_concat = np.concatenate(gts_list, axis=2)

        inputs_concat, gts_concat = self._crop_patch(inputs_concat, gts_concat)
        inputs_list = [inputs_concat[:, :, i*self.n_colors:(i+1)*self.n_colors] for i in range(self.n_seq)]
        gts_list = [gts_concat[:, :, i*self.n_colors:(i+1)*self.n_colors] for i in range(self.n_seq)]
        inputs = np.array(inputs_list)
        gts = np.array(gts_list)

        input_tensors = np2Tensor(*inputs, rgb_range=self.rgb_range, n_colors=self.n_colors)
        gt_tensors = np2Tensor(*gts, rgb_range=self.rgb_range, n_colors=self.n_colors)
        return torch.stack(input_tensors), torch.stack(gt_tensors), filenames, filenames_prompts

    def __len__(self):
        return self.num_frame

    def _get_index(self, idx):
        return idx % self.num_frame

    def _find_video_num(self, idx, n_frame):
        for i, j in enumerate(n_frame):
            if idx < j: return i, idx
            else: idx -= j

    def _load_file(self, idx):
        idx = self._get_index(idx)
        n_poss_frames = [n - self.n_seq + 1 for n in self.n_frames_video]
        video_idx, frame_idx = self._find_video_num(idx, n_poss_frames)
        f_gts = self.images_gt[video_idx][frame_idx:frame_idx + self.n_seq]
        f_inputs = self.images_input[video_idx][frame_idx:frame_idx + self.n_seq]
        inputs = []
        gts = np.array([imageio.imread(hr_name) for hr_name in f_gts])
        # inputs = np.array([imageio.imread(lr_name) for lr_name in f_inputs])
        inputs = []
        for lr_name in f_inputs:
            lq_img = imageio.imread(lr_name)
            h,w,_ = lq_img.shape
            lq_img_ = cv2.resize(lq_img, (w//4, h//4), 
                                 interpolation=cv2.INTER_CUBIC)
            inputs.append(lq_img_)
        inputs = np.array(inputs)
        filenames = [os.path.split(os.path.dirname(name))[-1] + '.' + os.path.splitext(os.path.basename(name))[0]
                     for name in f_gts]
        filenames_prompts = [x for x in f_inputs]
        return inputs, gts, filenames, filenames_prompts

    def _load_file_from_loaded_data(self, idx):
        idx = self._get_index(idx)

        n_poss_frames = [n - self.n_seq + 1 for n in self.n_frames_video]
        video_idx, frame_idx = self._find_video_num(idx, n_poss_frames)
        gts = self.data_gt[video_idx][frame_idx:frame_idx + self.n_seq]
        inputs = self.data_input[video_idx][frame_idx:frame_idx + self.n_seq]
        filenames = [os.path.split(os.path.dirname(name))[-1] + '.' + os.path.splitext(os.path.basename(name))[0]
                     for name in self.images_gt[video_idx][frame_idx:frame_idx + self.n_seq]]
        return inputs, gts, filenames

    def _crop_patch(self, lr_seq, hr_seq, patch_size=48, scale=4):
        ih, iw, _ = lr_seq.shape
        pw = random.randrange(0, iw - patch_size + 1)
        ph = random.randrange(0, ih - patch_size + 1)

        hpw, hph = scale * pw, scale * ph
        hr_patch_size = scale * patch_size

        lr_patch_seq = lr_seq[ph:ph+patch_size, pw:pw+patch_size, :]
        hr_patch_seq = hr_seq[hph:hph+hr_patch_size, hpw:hpw+hr_patch_size, :]
        if not self.no_augment and self.phase == "train":
            lr_patch_seq, hr_patch_seq = random_augmentation(lr_patch_seq, hr_patch_seq)
        return lr_patch_seq, hr_patch_seq