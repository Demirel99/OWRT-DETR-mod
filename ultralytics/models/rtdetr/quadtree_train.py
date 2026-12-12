from copy import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from ultralytics.data import build_dataloader
from ultralytics.engine.model import Model
from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.nn.tasks import QuadtreeRTDETRDetectionModel
from ultralytics.utils import LOGGER, RANK, colorstr
from ultralytics.utils.plotting import output_to_target, plot_images
from ultralytics.utils.torch_utils import torch_distributed_zero_first

from .quadtree_data import CachedQuadtreeDataset


@torch.no_grad()
def _reconstruct_for_plot(tokens: torch.Tensor, meta: torch.Tensor, valid_mask: torch.Tensor, out_size: int = 640):
    """Reconstructs up to 16 Quadtree token sets into (B_vis, 3, out_size, out_size) RGB tensors for Ultralytics plots."""
    B = min(len(tokens), 16)
    canvas = torch.zeros((B, 3, out_size, out_size), dtype=torch.float32)
    toks = tokens[:B].detach().float().cpu()
    ms = meta[:B].detach().float().cpu()
    vm = valid_mask[:B].detach().bool().cpu()

    for b in range(B):
        idx = torch.where(vm[b])[0]
        for i in idx.tolist():
            cx, cy, wn, hn = ms[b, i].tolist()
            x1 = max(0, int(round((cx - 0.5 * wn) * out_size)))
            y1 = max(0, int(round((cy - 0.5 * hn) * out_size)))
            x2 = min(out_size, int(round((cx + 0.5 * wn) * out_size)))
            y2 = min(out_size, int(round((cy + 0.5 * hn) * out_size)))
            if x2 > x1 and y2 > y1:
                patch = F.interpolate(toks[b, i].unsqueeze(0), size=(y2 - y1, x2 - x1), mode='nearest')
                canvas[b, :, y1:y2, x1:x2] = patch.squeeze(0)
    return canvas


class QuadtreeRTDETRValidator(RTDETRValidator):
    """Validator for CachedQuadtreeDataset outputting standard Ultralytics COCO metrics."""

    def build_dataset(self, img_path, mode='val', batch=None):
        return CachedQuadtreeDataset(
            split_dir=img_path,
            data=self.data,
            augment=False,
            hyp=self.args,
            cache_ram=(self.args.cache == 'ram'),
            bg_token_drop_prob=0.0,
            prefix=colorstr(f'{mode}: '),
        )

    def get_dataloader(self, dataset_path, batch_size):
        dataset = self.build_dataset(dataset_path, batch=batch_size, mode=self.args.split)
        return build_dataloader(dataset, batch_size, self.args.workers, shuffle=False, rank=-1)

    def preprocess(self, batch):
        tokens = batch['img'].to(self.device, non_blocking=True)
        tokens = tokens.half() if self.args.half else tokens.float()
        meta = batch['meta'].to(self.device, non_blocking=True)
        meta = meta.half() if self.args.half else meta.float()
        valid_mask = batch['valid_mask'].to(self.device, non_blocking=True).bool()

        batch['img'] = (tokens, meta, valid_mask)
        batch['meta'] = meta
        batch['valid_mask'] = valid_mask
        for k in ('batch_idx', 'cls', 'bboxes'):
            batch[k] = batch[k].to(self.device, non_blocking=True)
        return batch

    def plot_val_samples(self, batch, ni):
        tokens, meta, valid_mask = batch['img']
        vis = _reconstruct_for_plot(tokens, meta, valid_mask, out_size=640)
        plot_images(
            vis,
            batch['batch_idx'],
            batch['cls'].squeeze(-1),
            batch['bboxes'],
            paths=batch['im_file'],
            fname=self.save_dir / f'val_batch{ni}_labels.jpg',
            names=self.names,
            on_plot=self.on_plot,
        )

    def plot_predictions(self, batch, preds, ni):
        tokens, meta, valid_mask = batch['img']
        vis = _reconstruct_for_plot(tokens, meta, valid_mask, out_size=640)
        scale = 640.0 / float(self.args.imgsz)
        scaled_preds = [p.clone() for p in preds]
        for p in scaled_preds:
            if len(p):
                p[:, :4] *= scale
        plot_images(
            vis,
            *output_to_target(scaled_preds, max_det=self.args.max_det),
            paths=batch['im_file'],
            fname=self.save_dir / f'val_batch{ni}_pred.jpg',
            names=self.names,
            on_plot=self.on_plot,
        )


class QuadtreeRTDETRTrainer(RTDETRTrainer):
    """Trainer for QuadtreeRTDETRDetectionModel on CachedQuadtreeDataset."""

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
      from ultralytics.utils import DEFAULT_CFG
      super().__init__(cfg or DEFAULT_CFG, overrides, _callbacks)
      # Keep TensorBoard scalar logging, skip torch.jit.trace graph logging (incompatible with dn_meta=None)
      self.callbacks['on_train_start'] = [
          cb for cb in self.callbacks.get('on_train_start', [])
          if getattr(cb, '__module__', '') != 'ultralytics.utils.callbacks.tensorboard'
      ]
      
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = QuadtreeRTDETRDetectionModel(cfg, nc=self.data['nc'], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode='val', batch=None):
        return CachedQuadtreeDataset(
            split_dir=img_path,
            data=self.data,
            augment=(mode == 'train'),
            hyp=self.args,
            cache_ram=(self.args.cache == 'ram'),
            bg_token_drop_prob=0.05 if mode == 'train' else 0.0,
            prefix=colorstr(f'{mode}: '),
        )

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        assert mode in ('train', 'val')
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        workers = self.args.workers if mode == 'train' else self.args.workers * 2
        return build_dataloader(dataset, batch_size, workers, shuffle=(mode == 'train'), rank=rank)

    def preprocess_batch(self, batch):
        # IMPORTANT: cached tokens are already normalized in [0, 1]; do NOT divide by 255
        batch['img'] = batch['img'].to(self.device, non_blocking=True).float()
        batch['meta'] = batch['meta'].to(self.device, non_blocking=True).float()
        batch['valid_mask'] = batch['valid_mask'].to(self.device, non_blocking=True).bool()
        for k in ('cls', 'bboxes', 'batch_idx'):
            batch[k] = batch[k].to(self.device, non_blocking=True)
        return batch

    def get_validator(self):
        self.loss_names = 'giou_loss', 'cls_loss', 'l1_loss'
        return QuadtreeRTDETRValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def plot_training_samples(self, batch, ni):
        vis = _reconstruct_for_plot(batch['img'], batch['meta'], batch['valid_mask'], out_size=640)
        plot_images(
            vis,
            batch['batch_idx'],
            batch['cls'].squeeze(-1),
            batch['bboxes'],
            paths=batch['im_file'],
            fname=self.save_dir / f'train_batch{ni}.jpg',
            on_plot=self.on_plot,
        )

    def build_optimizer(self, model, name='auto', lr=0.0001, momentum=0.9, decay=1e-4, iterations=1e5):
        """
        Matches BaseTrainer param grouping (biases first for warmup_bias_lr),
        while using 0.2x LR on the pretrained MobileNetV2 patch stem.
        """
        if name == 'auto':
            name = 'AdamW'
        bn = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)

        biases, main_w, main_bn, stem_w, stem_bn = [], [], [], [], []
        for module_name, module in model.named_modules():
            is_stem = '.patch_stem.stem.' in module_name or module_name.startswith('net.patch_stem.stem')
            for param_name, param in module.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                fullname = f'{module_name}.{param_name}' if module_name else param_name
                if 'bias' in fullname:
                    biases.append(param)
                elif isinstance(module, bn):
                    (stem_bn if is_stem else main_bn).append(param)
                else:
                    (stem_w if is_stem else main_w).append(param)

        stem_lr = lr * 0.2
        if name in ('Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam'):
            optimizer = getattr(optim, name)(biases, lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
        elif name == 'SGD':
            optimizer = optim.SGD(biases, lr=lr, momentum=momentum, nesterov=True)
        else:
            return super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)

        optimizer.add_param_group({'params': main_w, 'lr': lr, 'weight_decay': decay})
        optimizer.add_param_group({'params': main_bn, 'lr': lr, 'weight_decay': 0.0})
        if stem_w:
            optimizer.add_param_group({'params': stem_w, 'lr': stem_lr, 'weight_decay': decay})
        if stem_bn:
            optimizer.add_param_group({'params': stem_bn, 'lr': stem_lr, 'weight_decay': 0.0})

        LOGGER.info(
            f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, stem_lr={stem_lr}) "
            f'groups: bias={len(biases)}, main_w={len(main_w)}, stem_w={len(stem_w)}'
        )
        return optimizer


class QuadtreeRTDETR(Model):
    """Ultralytics Model wrapper for Quadtree RT-DETR."""

    def __init__(self, model='ultralytics/cfg/models/RTDETR/rtdetr-quadtree.yaml') -> None:
        super().__init__(model=model, task='detect')

    @property
    def task_map(self) -> dict:
        return {
            'detect': {
                'predictor': RTDETRPredictor,
                'validator': QuadtreeRTDETRValidator,
                'trainer': QuadtreeRTDETRTrainer,
                'model': QuadtreeRTDETRDetectionModel,
            }
        }
