import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ultralytics.utils import LOGGER, TQDM


def _is_ignored_category(name: str) -> bool:
    low = name.lower()
    return ('ignor' in low) or ('swimmer-boat' in low)


class CachedQuadtreeDataset(Dataset):
    """
    Loads pretokenized Quadtree .pt files produced by pretokenize_seadronessee.py.
    Handles class remapping (drops empty supercategory 0), builds fast label summary for plots,
    and applies online token-level augmentations during training.
    """

    def __init__(
        self,
        split_dir: str | Path,
        data: dict | None = None,
        augment: bool = True,
        hyp=None,
        cache_ram: bool = False,
        bg_token_drop_prob: float = 0.05,
        prefix: str = '',
    ):
        super().__init__()
        self.split_dir = Path(split_dir)
        self.augment = augment
        self.hyp = hyp
        self.bg_token_drop_prob = bg_token_drop_prob
        self.prefix = prefix

        index_path = self.split_dir / 'index.json'
        assert index_path.exists(), f'Missing cache index: {index_path}'
        manifest = json.loads(index_path.read_text(encoding='utf-8'))

        raw_cats = {int(k): str(v) for k, v in manifest.get('categories', {}).items()}
        self.orig_to_target = self._build_label_remap(raw_cats, data)
        self.pt_files = [self.split_dir / s for s in manifest['samples'] if (self.split_dir / s).exists()]
        assert self.pt_files, f'No .pt cache files found under {self.split_dir}'

        # Lightweight label cache for BaseTrainer.plot_training_labels()
        self.labels = self._load_or_build_label_summary()

        self.ram_cache = None
        if cache_ram:
            self.ram_cache = [
                torch.load(p, map_location='cpu', weights_only=False)
                for p in TQDM(self.pt_files, desc=f'{prefix}Caching .pt tokens to RAM')
            ]

    @staticmethod
    def _build_label_remap(raw_cats: dict[int, str], data: dict | None) -> dict[int, int]:
        if data and 'names' in data:
            target_by_name = {str(v).strip().lower(): int(k) for k, v in data['names'].items()}
            remap = {}
            for orig_id, orig_name in raw_cats.items():
                key = orig_name.strip().lower()
                if key in target_by_name:
                    remap[orig_id] = target_by_name[key]
                elif not _is_ignored_category(orig_name):
                    LOGGER.warning(f"Class '{orig_name}' (id={orig_id}) in cache not found in data YAML; ignoring.")
            return remap

        active = sorted(k for k, v in raw_cats.items() if not _is_ignored_category(v))
        return {orig_id: idx for idx, orig_id in enumerate(active)}

    def _remap_gt(self, gt_boxes: torch.Tensor, gt_labels: torch.Tensor):
        if len(gt_labels) == 0:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

        keep_boxes, keep_labels = [], []
        for b, l in zip(gt_boxes, gt_labels.tolist()):
            if int(l) in self.orig_to_target:
                keep_boxes.append(b)
                keep_labels.append(self.orig_to_target[int(l)])
        if not keep_boxes:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

        boxes = torch.stack(keep_boxes, dim=0).float()
        # Clamp strictly inside (0, 1) for stable inverse_sigmoid in CDN
        boxes[:, :2] = boxes[:, :2].clamp(1e-4, 1.0 - 1e-4)
        boxes[:, 2:] = boxes[:, 2:].clamp(1e-4, 1.0)
        labels = torch.tensor(keep_labels, dtype=torch.long)
        return boxes, labels

    def _load_or_build_label_summary(self):
        summary_path = self.split_dir / 'labels_summary.pt'
        remap_sig = sorted(self.orig_to_target.items())
        if summary_path.exists():
            try:
                saved = torch.load(summary_path, map_location='cpu', weights_only=False)
                if saved.get('remap') == remap_sig and len(saved.get('labels', [])) == len(self.pt_files):
                    return saved['labels']
            except Exception:
                pass

        labels = []
        for p in TQDM(self.pt_files, desc=f'{self.prefix}Indexing cached labels'):
            payload = torch.load(p, map_location='cpu', weights_only=False)
            boxes, cls = self._remap_gt(payload['gt_boxes'], payload['gt_labels'])
            labels.append({
                'cls': cls.numpy()[:, None].astype(np.float32),
                'bboxes': boxes.numpy().astype(np.float32),
            })
        try:
            torch.save({'remap': remap_sig, 'labels': labels}, summary_path)
        except Exception:
            pass
        return labels

    def __len__(self) -> int:
        return len(self.pt_files)

    def _augment(self, tokens: torch.Tensor, meta: torch.Tensor, valid_mask: torch.Tensor, gt_boxes: torch.Tensor):
        fliplr = float(getattr(self.hyp, 'fliplr', 0.5)) if self.hyp is not None else 0.5
        flipud = float(getattr(self.hyp, 'flipud', 0.0)) if self.hyp is not None else 0.0

        # 1. Horizontal flip
        if random.random() < fliplr:
            tokens = tokens.flip(-1)
            meta[valid_mask, 0] = 1.0 - meta[valid_mask, 0]
            if len(gt_boxes):
                gt_boxes[:, 0] = 1.0 - gt_boxes[:, 0]

        # 2. Vertical flip (useful for top-down UAV imagery if flipud > 0)
        if flipud > 0.0 and random.random() < flipud:
            tokens = tokens.flip(-2)
            meta[valid_mask, 1] = 1.0 - meta[valid_mask, 1]
            if len(gt_boxes):
                gt_boxes[:, 1] = 1.0 - gt_boxes[:, 1]

        # 3. Image-consistent photometric jitter across valid tokens
        if valid_mask.any() and random.random() < 0.7:
            gain = random.uniform(0.82, 1.18)
            bias = random.uniform(-0.06, 0.06)
            ch_scale = torch.empty((1, 3, 1, 1)).uniform_(0.92, 1.08)
            tokens[valid_mask] = (tokens[valid_mask] * gain * ch_scale + bias).clamp_(0.0, 1.0)

        # 4. Pure-background token dropout (never drops tokens overlapping any GT box)
        if self.bg_token_drop_prob > 0.0 and int(valid_mask.sum()) > 32:
            v_idx = torch.where(valid_mask)[0]
            if len(gt_boxes) > 0:
                pm = meta[v_idx]  # (Nv, 4)
                px1, py1 = pm[:, 0] - 0.5 * pm[:, 2], pm[:, 1] - 0.5 * pm[:, 3]
                px2, py2 = pm[:, 0] + 0.5 * pm[:, 2], pm[:, 1] + 0.5 * pm[:, 3]
                gx1, gy1 = gt_boxes[:, 0] - 0.5 * gt_boxes[:, 2], gt_boxes[:, 1] - 0.5 * gt_boxes[:, 3]
                gx2, gy2 = gt_boxes[:, 0] + 0.5 * gt_boxes[:, 2], gt_boxes[:, 1] + 0.5 * gt_boxes[:, 3]
                inter_w = (torch.minimum(px2[:, None], gx2[None, :]) - torch.maximum(px1[:, None], gx1[None, :])).clamp_(min=0.0)
                inter_h = (torch.minimum(py2[:, None], gy2[None, :]) - torch.maximum(py1[:, None], gy1[None, :])).clamp_(min=0.0)
                is_bg = (inter_w * inter_h <= 0.0).all(dim=1)
            else:
                is_bg = torch.ones(len(v_idx), dtype=torch.bool)

            bg_idx = v_idx[is_bg]
            if len(bg_idx) > 0:
                drop = torch.rand(len(bg_idx)) < self.bg_token_drop_prob
                drop_idx = bg_idx[drop]
                if len(drop_idx) < int(valid_mask.sum()) - 8:
                    valid_mask[drop_idx] = False
                    tokens[drop_idx] = 0.0
                    meta[drop_idx] = 0.0

        return tokens, meta, valid_mask, gt_boxes

    def __getitem__(self, idx: int) -> dict:
        if self.ram_cache is not None:
            payload = self.ram_cache[idx]
        else:
            payload = torch.load(self.pt_files[idx], map_location='cpu', weights_only=False)

        tokens = payload['tokens'].float().clone()
        meta = payload['meta'].float().clone()
        valid_mask = payload['valid_mask'].bool().clone()
        gt_boxes, gt_labels = self._remap_gt(payload['gt_boxes'], payload['gt_labels'])
        img_w, img_h = payload['img_size']

        if self.augment:
            tokens, meta, valid_mask, gt_boxes = self._augment(tokens, meta, valid_mask, gt_boxes)

        return {
            'img': tokens,                               # (N, 3, 16, 16) float32 [0, 1]
            'meta': meta,                                # (N, 4) float32 normalized
            'valid_mask': valid_mask,                    # (N,) bool
            'cls': gt_labels.unsqueeze(-1).float(),      # (M, 1)
            'bboxes': gt_boxes.float(),                  # (M, 4)
            'ori_shape': (int(img_h), int(img_w)),       # (H, W)
            'resized_shape': (int(img_h), int(img_w)),
            'im_file': str(payload.get('file_name', self.pt_files[idx].name)),
        }

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        imgs = torch.stack([b['img'] for b in batch], dim=0)
        metas = torch.stack([b['meta'] for b in batch], dim=0)
        valid_masks = torch.stack([b['valid_mask'] for b in batch], dim=0)

        cls_list = [b['cls'] for b in batch]
        bbox_list = [b['bboxes'] for b in batch]
        batch_idx = torch.cat([torch.full((len(b['cls']),), i, dtype=torch.long) for i, b in enumerate(batch)], dim=0)

        return {
            'img': imgs,
            'meta': metas,
            'valid_mask': valid_masks,
            'cls': torch.cat(cls_list, dim=0),
            'bboxes': torch.cat(bbox_list, dim=0),
            'batch_idx': batch_idx,
            'ori_shape': [b['ori_shape'] for b in batch],
            'resized_shape': [b['resized_shape'] for b in batch],
            'im_file': [b['im_file'] for b in batch],
        }
