"""Deterministic one-step evaluation of pinned Kronos checkpoints.

Implements the official architecture's inference path with functional PyTorch.
See KRONOS.md for the model revision, reference implementation and license.
No model repository code is imported or executed.
"""
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load


class _Network:
    """Read the same verified byte sequence that was hashed by the caller."""
    def __init__(self, reader, name, device):
        self.config = json.loads(reader(name, "config.json"))
        tensors = load(reader(name, "model.safetensors"))
        self.w = {k: v.to(device=device) for k, v in tensors.items()}

    def linear(self, key, x):
        return F.linear(x, self.w[key+".weight"], self.w.get(key+".bias"))

    def norm(self, key, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.w[key+".weight"]

    def attention(self, key, context, sibling=None):
        # Use checkpoint rotary frequencies to derive the head width. The
        # conditional head has a different head count from the causal blocks.
        freq = self.w[key+".rotary.inv_freq"]
        width = freq.numel()*2

        def project(tensor, part):
            z = self.linear(key+"."+part+"_proj", tensor)
            return z.unflatten(-1, (-1, width)).transpose(1, 2)

        q = project(context if sibling is None else sibling, "q")
        k, v = project(context, "k"), project(context, "v")
        # The single-token conditional query uses position zero for the whole context.
        if sibling is None:
            pos = torch.arange(q.size(2), device=q.device, dtype=q.dtype)
            angle = torch.outer(pos, freq).repeat(1, 2)
            c, s = angle.cos(), angle.sin()

            def rotate(t):
                x, y = t.chunk(2, -1)
                return t*c + torch.cat((-y, x), -1)*s

            q, k = rotate(q), rotate(k)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=sibling is None)
        return self.linear(key+".out_proj", z.transpose(1, 2).flatten(2))

    def blocks(self, key, z, count):
        for i in range(count):
            layer = f"{key}.{i}"
            z = z + self.attention(layer+".self_attn", self.norm(layer+".norm1", z))
            source = self.norm(layer+".norm2", z)
            expansion = F.silu(self.linear(layer+".ffn.w1", source)) * self.linear(layer+".ffn.w3", source)
            z = z + self.linear(layer+".ffn.w2", expansion)
        return z


class Forecast:
    def __init__(self, reader, tokenizer_name, model_name, device):
        self.device = device
        self.tokenizer = _Network(reader, tokenizer_name, device)
        self.model = _Network(reader, model_name, device)
        self.bits = 2**torch.arange(10, device=device, dtype=torch.long)

    def _encode(self, values):
        net = self.tokenizer
        z = net.blocks("encoder", net.linear("embed", values), net.config["n_enc_layers"]-1)
        # The binary spherical quantizer preserves the sign under normalization.
        positive = net.linear("quant_embed", z) > 0
        return tuple((b*self.bits).sum(-1) for b in positive.chunk(2, -1))

    def _next(self, tokens, stamp):
        net = self.model
        emb = [net.w[f"embedding.emb_s{i+1}.weight"][ids] for i, ids in enumerate(tokens)]
        z = net.linear("embedding.fusion_proj", torch.cat(emb, -1)*math.sqrt(net.config["d_model"]))
        # Match the reference addition order for calendar features.
        names = ("minute", "hour", "weekday", "day", "month")
        time = sum(net.w[f"time_emb.{names[i]}_embed.weight"][stamp[..., i]] for i in (1, 2, 3, 4, 0))
        h = net.norm("norm", net.blocks("transformer", z+time, net.config["n_layers"]))
        token1 = net.linear("head.proj_s1", h[:, -1:]).argmax(-1)
        sibling = net.w["embedding.emb_s1.weight"][token1]
        addition = net.attention("dep_layer.cross_attn", h, sibling)
        conditional = net.norm("dep_layer.norm", h[:, -1:]+addition)
        return token1, net.linear("head.proj_s2", conditional).argmax(-1)

    def _decode(self, tokens):
        net = self.tokenizer
        signs = torch.cat([(t.unsqueeze(-1) & self.bits) != 0 for t in tokens], -1)
        z = net.linear("post_quant_embed", (signs.float()*2-1)*(1/math.sqrt(20)))
        hidden = net.blocks("decoder", z, net.config["n_dec_layers"]-1)
        return net.linear("head", hidden[:, -1:])[:, 0, 3]

    @torch.inference_mode()
    def __call__(self, windows, timestamps):
        # Normalization never combines data from two dates/windows.
        x = np.asarray(windows, dtype=np.float32)
        mean = x.mean(axis=1, keepdims=True)
        scale = x.std(axis=1, keepdims=True)+1e-5
        values = np.clip((x-mean)/scale, -5, 5)
        stamp = torch.as_tensor(timestamps, dtype=torch.long, device=self.device)
        observed = self._encode(torch.as_tensor(values, device=self.device))
        predicted = self._next(observed, stamp)
        sequence = tuple(torch.cat((past, future), 1) for past, future in zip(observed, predicted))
        close = self._decode(sequence).cpu().numpy()*scale[:, 0, 3]+mean[:, 0, 3]
        if not np.isfinite(close).all() or np.any(close <= 0):
            raise ValueError("Kronos의 다음 종가 예측이 올바르지 않습니다.")
        return (close.astype(np.float64)/x[:, -1, 3]-1).tolist()
