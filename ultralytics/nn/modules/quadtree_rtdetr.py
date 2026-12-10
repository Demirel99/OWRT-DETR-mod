import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, normal_, xavier_uniform_
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

from ultralytics.models.utils.ops import get_cdn_group
from .transformer import MLP
from .utils import _get_clones, bias_init_with_prob, inverse_sigmoid, linear_init_

__all__ = ('QuadtreeRTDETRNet',)


class PretrainedPatchStem(nn.Module):
    """
    Runs ImageNet-pretrained MobileNetV2 early stages (up to stride 4) ONLY on valid tokens.
    Preserves a 4x4 intra-patch spatial grid so sub-16px object offsets are retained.
    """

    def __init__(self, d_model: int = 256, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        mv2 = models.mobilenet_v2(weights=weights)
        # features[0..3]: stride 2 -> 1 -> 2 -> 1 (total stride 4 => 16x16 -> 4x4, 24 channels)
        self.stem = nn.Sequential(*list(mv2.features.children())[:4])
        self.sub_pos = nn.Parameter(torch.randn(1, 24, 4, 4) * 0.02)
        self.proj = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(24 * 4 * 4, d_model),
            nn.LayerNorm(d_model),
        )
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, 3, s_rep, s_rep), valid_mask: (B, N)
        B, N = tokens.shape[:2]
        dtype = self.proj[1].weight.dtype
        out = tokens.new_zeros((B, N, self.proj[1].out_features), dtype=dtype)

        if not valid_mask.any():
            return out

        x = tokens[valid_mask].to(dtype=self.mean.dtype)  # (N_valid, 3, H, W)
        x = (x - self.mean) / self.std
        feat = self.stem(x)                               # (N_valid, 24, H/4, W/4)
        if feat.shape[-2:] != (4, 4):
            feat = F.adaptive_avg_pool2d(feat, (4, 4))
        feat = feat + self.sub_pos.to(dtype=feat.dtype)
        out[valid_mask] = self.proj(feat).to(dtype=dtype)
        return out


class QuadtreePositionalEncoding(nn.Module):
    """
    Pixel-scale 2D sinusoidal encoding of (cx, cy, w, h) + continuous log-scale embedding.
    """

    def __init__(self, d_model: int = 256, coord_scale: float = 1000.0, temperature: float = 10000.0):
        super().__init__()
        assert d_model % 8 == 0, 'd_model must be divisible by 8'
        self.coord_scale = coord_scale
        pos_dim = d_model // 8  # 4 coords * (sin + cos) * pos_dim = d_model
        omega = 1.0 / (temperature ** (torch.arange(pos_dim, dtype=torch.float32) / pos_dim))
        self.register_buffer('omega', omega)

        self.mlp = nn.Sequential(
            nn.Linear(d_model + 4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, meta: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        m = meta.to(dtype=self.omega.dtype)
        angles = (m * self.coord_scale).unsqueeze(-1) * self.omega  # (B, N, 4, pos_dim)
        sincos = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        log_wh = torch.stack([
            m[..., 0],
            m[..., 1],
            torch.log(m[..., 2].clamp(min=1e-5)),
            torch.log(m[..., 3].clamp(min=1e-5)),
        ], dim=-1)
        pos = self.mlp(torch.cat([sincos, log_wh], dim=-1))
        if valid_mask is not None:
            pos = pos * valid_mask.unsqueeze(-1).to(dtype=pos.dtype)
        return pos


class BoxRelativeAttentionBias(nn.Module):
    """
    Computes continuous 2D geometric relative attention bias (dx, dy, dw, dh) -> (B, H, Lq, Lk).
    Gives attention heads convolutional-like spatial locality across irregular patch sizes.
    """

    def __init__(self, num_heads: int = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, num_heads),
        )
        normal_(self.mlp[-1].weight, std=1e-3)
        constant_(self.mlp[-1].bias, 0.0)

    def forward(self, boxes_q: torch.Tensor, boxes_k: torch.Tensor) -> torch.Tensor:
        dtype = self.mlp[0].weight.dtype
        q = boxes_q.to(dtype=dtype).unsqueeze(2)  # (B, Lq, 1, 4)
        k = boxes_k.to(dtype=dtype).unsqueeze(1)  # (B, 1, Lk, 4)

        dx = (k[..., 0] - q[..., 0]) / (q[..., 2] + 1e-5)
        dy = (k[..., 1] - q[..., 1]) / (q[..., 3] + 1e-5)
        rel_x = torch.sign(dx) * torch.log1p(dx.abs())
        rel_y = torch.sign(dy) * torch.log1p(dy.abs())
        rel_w = torch.log((k[..., 2] + 1e-5) / (q[..., 2] + 1e-5))
        rel_h = torch.log((k[..., 3] + 1e-5) / (q[..., 3] + 1e-5))

        geom = torch.stack([rel_x, rel_y, rel_w, rel_h], dim=-1)  # (B, Lq, Lk, 4)
        return self.mlp(geom).permute(0, 3, 1, 2)                 # (B, H, Lq, Lk)


class BiasedMultiheadAttention(nn.Module):
    """Multi-head attention supporting additive 4D spatial bias, CDN attn_mask, and key_padding_mask."""

    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            xavier_uniform_(m.weight)
            constant_(m.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_bias: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = query.shape
        Lk = key.shape[1]

        q = self.q_proj(query).view(B, Lq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Lk, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Lk, self.nhead, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Lq, Lk)
        if rel_bias is not None:
            logits = logits + rel_bias.to(dtype=logits.dtype)

        mask_val = -1e4 if logits.dtype == torch.float16 else -1e9
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                logits = logits.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), mask_val)
            else:
                logits = logits + attn_mask.unsqueeze(0).unsqueeze(0).to(dtype=logits.dtype)
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(1), mask_val)

        attn = F.softmax(logits.float(), dim=-1).to(dtype=v.dtype)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Lq, D)
        return self.out_proj(out)


class QuadtreeEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer with 2D relative geometric attention bias."""

    def __init__(self, d_model: int = 256, nhead: int = 8, d_ffn: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.self_attn = BiasedMultiheadAttention(d_model, nhead, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )

    def forward(
        self,
        src: torch.Tensor,
        pos: torch.Tensor,
        rel_bias: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.norm1(src)
        q = k = x + pos
        src = src + self.dropout1(self.self_attn(q, k, x, rel_bias=rel_bias, key_padding_mask=key_padding_mask))
        src = src + self.dropout2(self.ffn(self.norm2(src)))
        return src * (~key_padding_mask).unsqueeze(-1).to(dtype=src.dtype)


class QuadtreeDecoderLayer(nn.Module):
    """DETR decoder layer with CDN-masked self-attention & box-modulated cross-attention."""

    def __init__(self, d_model: int = 256, nhead: int = 8, d_ffn: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.self_attn = BiasedMultiheadAttention(d_model, nhead, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.cross_attn = BiasedMultiheadAttention(d_model, nhead, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        query_pos: torch.Tensor,
        memory: torch.Tensor,
        memory_pos: torch.Tensor,
        cross_rel_bias: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Self-attention among queries (+ CDN group mask)
        q = k = tgt + query_pos
        tgt = tgt + self.dropout1(self.self_attn(q, k, tgt, attn_mask=self_attn_mask))
        tgt = self.norm1(tgt)

        # Box-modulated cross-attention to adaptive Quadtree tokens
        tgt = tgt + self.dropout2(
            self.cross_attn(
                tgt + query_pos,
                memory + memory_pos,
                memory,
                rel_bias=cross_rel_bias,
                key_padding_mask=memory_key_padding_mask,
            )
        )
        tgt = self.norm2(tgt)

        # FFN
        tgt = tgt + self.dropout3(self.ffn(tgt))
        return self.norm3(tgt)


class QuadtreeRTDETRNet(nn.Module):
    """
    Backbone-free adaptive-patch RT-DETR operating on cached (tokens, meta, valid_mask).
    Outputs the exact 5-tuple expected by Ultralytics RTDETRDetectionLoss / RTDETRValidator.
    """

    export = False

    def __init__(
        self,
        nc: int = 5,
        hd: int = 256,
        nq: int = 200,
        nh: int = 8,
        nel: int = 4,
        ndl: int = 6,
        d_ffn: int = 1024,
        dropout: float = 0.1,
        eval_idx: int = -1,
        nd: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        pretrained_stem: bool = True,
    ):
        super().__init__()
        self.nc = nc
        self.hidden_dim = hd
        self.num_queries = nq
        self.nhead = nh
        self.num_decoder_layers = ndl
        self.eval_idx = eval_idx if eval_idx >= 0 else ndl + eval_idx

        # 1. Patch stem + positional encoding
        self.patch_stem = PretrainedPatchStem(d_model=hd, pretrained=pretrained_stem)
        self.pos_enc = QuadtreePositionalEncoding(d_model=hd)

        # 2. Geometry-biased token encoder
        self.enc_rel_bias = BoxRelativeAttentionBias(num_heads=nh)
        self.encoder_layers = _get_clones(QuadtreeEncoderLayer(hd, nh, d_ffn, dropout), nel)
        self.enc_norm = nn.LayerNorm(hd)

        # 3. 2-stage encoder query selection
        self.enc_output = nn.Sequential(nn.Linear(hd, hd), nn.LayerNorm(hd))
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(hd, hd, 4, num_layers=3)

        # Fallback query embeddings/anchors when an image has fewer valid tokens than nq
        self.fallback_feat = nn.Parameter(torch.randn(nq, hd) * 0.02)
        fb_boxes = torch.full((nq, 4), 0.5)
        fb_boxes[:, 2:] = 0.1
        self.register_buffer('fallback_anchors', inverse_sigmoid(fb_boxes))

        # 4. CDN + Decoder
        self.denoising_class_embed = nn.Embedding(nc + 1, hd)
        self.num_denoising = nd
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

        self.query_pos_head = MLP(4, 2 * hd, hd, num_layers=2)
        self.cross_rel_bias = BoxRelativeAttentionBias(num_heads=nh)
        self.decoder_layers = _get_clones(QuadtreeDecoderLayer(hd, nh, d_ffn, dropout), ndl)
        self.dec_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])

        self._reset_parameters()

    def _reset_parameters(self):
        bias_cls = bias_init_with_prob(0.01) / 80 * max(self.nc, 1)
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)
        linear_init_(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)

    def _select_queries(
        self,
        memory: torch.Tensor,
        meta: torch.Tensor,
        valid_mask: torch.Tensor,
        dn_embed: torch.Tensor | None = None,
        dn_bbox: torch.Tensor | None = None,
    ):
        B, N, _ = memory.shape
        Q = self.num_queries
        k = min(Q, N)

        enc_feat = self.enc_output(memory) * valid_mask.unsqueeze(-1).to(dtype=memory.dtype)
        enc_scores_all = self.enc_score_head(enc_feat)

        scores_max = enc_scores_all.max(-1).values.masked_fill(~valid_mask, -1e9)
        topk_ind = torch.topk(scores_max, k, dim=1).indices
        batch_ind = torch.arange(B, device=memory.device).unsqueeze(-1).expand(-1, k)

        top_k_features = enc_feat[batch_ind, topk_ind]
        enc_scores = enc_scores_all[batch_ind, topk_ind]
        top_k_meta = meta[batch_ind, topk_ind]
        topk_valid = valid_mask[batch_ind, topk_ind]

        safe_meta = top_k_meta.clamp(min=0.005, max=0.995)
        top_k_anchors = inverse_sigmoid(safe_meta)

        if (~topk_valid).any():
            fb_anc = self.fallback_anchors[:k].unsqueeze(0).expand(B, -1, -1).to(dtype=top_k_anchors.dtype)
            fb_feat = self.fallback_feat[:k].unsqueeze(0).expand(B, -1, -1).to(dtype=top_k_features.dtype)
            top_k_anchors = torch.where(topk_valid.unsqueeze(-1), top_k_anchors, fb_anc)
            top_k_features = torch.where(topk_valid.unsqueeze(-1), top_k_features, fb_feat)

        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()

        if k < Q:
            fb_feat_p = self.fallback_feat[k:Q].unsqueeze(0).expand(B, -1, -1).to(dtype=top_k_features.dtype)
            fb_anc_p = self.fallback_anchors[k:Q].unsqueeze(0).expand(B, -1, -1).to(dtype=refer_bbox.dtype)
            fb_box_p = self.enc_bbox_head(fb_feat_p) + fb_anc_p
            top_k_features = torch.cat([top_k_features, fb_feat_p], dim=1)
            refer_bbox = torch.cat([refer_bbox, fb_box_p], dim=1)
            enc_bboxes = torch.cat([enc_bboxes, fb_box_p.sigmoid()], dim=1)
            enc_scores = torch.cat([enc_scores, self.enc_score_head(fb_feat_p)], dim=1)

        embeddings = top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            embeddings = embeddings.detach()

        if dn_bbox is not None and dn_embed is not None:
            refer_bbox = torch.cat([dn_bbox.to(dtype=refer_bbox.dtype), refer_bbox], dim=1)
            embeddings = torch.cat([dn_embed.to(dtype=embeddings.dtype), embeddings], dim=1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores

    def forward(
        self,
        tokens: torch.Tensor,
        meta: torch.Tensor,
        valid_mask: torch.Tensor,
        batch: dict | None = None,
    ):
        # 1. Patch embedding + positional encoding
        src = self.patch_stem(tokens, valid_mask)
        token_pos = self.pos_enc(meta, valid_mask)
        pad_mask = ~valid_mask

        # 2. Geometry-biased Token Encoder
        enc_bias = self.enc_rel_bias(meta, meta)
        for layer in self.encoder_layers:
            src = layer(src, token_pos, enc_bias, pad_mask)
        memory = self.enc_norm(src) * valid_mask.unsqueeze(-1).to(dtype=src.dtype)

        # 3. Contrastive DeNoising (training only)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )

        # 4. 2-Stage Encoder Query Selection
        output, refer_bbox, enc_bboxes, enc_scores = self._select_queries(
            memory, meta, valid_mask, dn_embed, dn_bbox
        )

        # 5. Box-Modulated Decoder with Iterative Box Refinement
        dec_bboxes, dec_cls = [], []
        last_refined_bbox = None
        cur_ref = refer_bbox.sigmoid()

        for i, layer in enumerate(self.decoder_layers):
            q_pos = self.query_pos_head(cur_ref)
            cross_bias = self.cross_rel_bias(cur_ref, meta)
            output = layer(
                output,
                q_pos,
                memory,
                token_pos,
                cross_bias,
                pad_mask,
                self_attn_mask=attn_mask,
            )

            delta = self.dec_bbox_head[i](output)
            refined_bbox = torch.sigmoid(delta + inverse_sigmoid(cur_ref))

            if self.training:
                dec_cls.append(self.dec_score_head[i](output))
                if i == 0:
                    dec_bboxes.append(refined_bbox)
                else:
                    dec_bboxes.append(torch.sigmoid(delta + inverse_sigmoid(last_refined_bbox)))
            elif i == self.eval_idx:
                dec_cls.append(self.dec_score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break

            last_refined_bbox = refined_bbox
            cur_ref = refined_bbox.detach() if self.training else refined_bbox

        dec_bboxes = torch.stack(dec_bboxes)
        dec_scores = torch.stack(dec_cls)
        x = (dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta)

        if self.training:
            return x
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)
