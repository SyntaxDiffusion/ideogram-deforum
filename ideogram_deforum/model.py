"""Ideogram 4.6 cut down to what a frame-by-frame loop needs: no padding, no masks, captions read once and kept on disk.

Uses the official `ideogram4` package for the network and the weights. Import this only after CUDA_VISIBLE_DEVICES is set."""
import hashlib
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from ideogram4 import PRESETS_4_6
from ideogram4 import pipeline_ideogram4_6 as official
from ideogram4.latent_norm import get_latent_norm
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Attention, Ideogram4_6Config, Ideogram4_6MLP, _apply_rotary_pos_emb
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
from transformers.initialization import no_init_weights

warnings.filterwarnings("ignore")
WEIGHTS, PRESET, DTYPE = "ideogram-ai/Ideogram-4.6-dev-fp8", PRESETS_4_6["V4_6_TURBO_12"], torch.bfloat16


def attention(self, x, segment_ids, cos, sin):
    """One picture, one caption: every token sees every token, so the mask can go (and with it a third of the time)."""
    b, n, _ = x.shape
    q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).unbind(2)
    q, k = _apply_rotary_pos_emb(self.norm_q(q).transpose(1, 2), self.norm_k(k).transpose(1, 2), cos, sin)
    return self.o(F.scaled_dot_product_attention(q, k, v.transpose(1, 2)).transpose(1, 2).reshape(b, n, self.hidden_size))


def mlp(self, x):
    """In pieces when the picture is large, to keep the memory peak down."""
    return torch.cat([self.w2(F.silu(self.w1(p)) * self.w3(p)) for p in x.split(8192, 1)], 1)


Ideogram4_6Attention.forward, Ideogram4_6MLP.forward = attention, mlp


class Ideogram:
    def __init__(self, captions, cache="cache/captions", log=print):
        start, self.cache, self.config = time.time(), Path(cache), official.Ideogram4_6PipelineConfig()
        self.config.weights_repo = WEIGHTS
        self.cache.mkdir(parents=True, exist_ok=True)
        self.read(captions)
        nothing = lambda module: None
        with no_init_weights(), mock.patch.object(torch.nn.Linear, "reset_parameters", nothing), mock.patch.object(torch.nn.Embedding, "reset_parameters", nothing):
            weights = official._load_indexed_or_single_state_dict(WEIGHTS, self.config.conditional_index_filename)
            self.net = official._build_transformer(Ideogram4_6Config(), weights, torch.device("cuda"), DTYPE)
            del weights
        self.vae = official._load_autoencoder(official._resolve_weights_file(WEIGHTS, self.config.autoencoder_filename), torch.device("cuda"), DTYPE)
        self.shift, self.scale = (x.cuda() for x in get_latent_norm())
        kind, source = self.net.embed_image_indicator.weight, self.net.reference_latent_indicator.weight[0]
        self.is_text, self.is_picture = (kind[0] + source).detach(), (kind[1] + source).detach()
        self.captions, self.positions, self.clocks = {}, {}, {}
        torch.cuda.empty_cache()
        log(f"Ideogram ready in {time.time() - start:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB on {torch.cuda.get_device_name(0)}")

    # captions -------------------------------------------------------------------------------------------------------------

    def file(self, caption):
        return self.cache / (hashlib.sha1(caption.encode()).hexdigest()[:16] + ".pt")

    @torch.inference_mode()
    def read(self, captions):
        """Turn captions into features once. The text model needs the card to itself, so this happens before the picture model is loaded."""
        new = [c for c in dict.fromkeys(captions) if not self.file(c).exists()]
        if not new:
            return
        with no_init_weights():
            tokenizer, encoder = official._load_qwen3_vl(WEIGHTS, torch.device("cuda"), DTYPE, tokenizer_subfolder=self.config.tokenizer_subfolder, text_encoder_subfolder=self.config.text_encoder_subfolder)
        pipeline, reader = official.Ideogram4_6Pipeline, SimpleNamespace(text_encoder=encoder, text_tokenizer=tokenizer, config=self.config)
        for caption in new:
            ids, n = pipeline._tokenize(reader, caption, add_generation_prompt=True)
            layers = pipeline._get_qwen3_vl_embeddings(reader, ids[None].cuda(), torch.ones_like(ids[None]).cuda(), torch.arange(n).cuda()[None])
            torch.save(torch.stack(layers, 0).permute(1, 2, 3, 0).reshape(1, n, -1).float().cpu(), self.file(caption))
        encoder.to("cpu")
        del encoder, reader
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def caption(self, text):
        if text not in self.captions:
            features = torch.load(self.file(text)).cuda().to(DTYPE)
            self.captions[text] = self.net.llm_cond_proj(self.net.llm_cond_norm(features)) + self.is_text
        return self.captions[text]

    # pictures as tokens, one per 16x16 pixels --------------------------------------------------------------------------------

    @torch.inference_mode()
    def encode(self, picture):
        x = torch.from_numpy(np.asarray(picture)).permute(2, 0, 1)[None].cuda().to(DTYPE) / 127.5 - 1
        z = self.vae.encoder(x)[:, :32].float()
        h, w = z.shape[2] // 2, z.shape[3] // 2
        return (z.view(1, 32, h, 2, w, 2).permute(0, 2, 4, 3, 5, 1).reshape(1, h * w, 128) - self.shift) / self.scale

    @torch.inference_mode()
    def decode(self, z, w, h):
        z = (z * self.scale + self.shift).view(1, h // 16, w // 16, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).reshape(1, 32, h // 8, w // 8)
        return ((self.vae.decoder(z.to(DTYPE)).float().clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()

    def noise(self, seed, w, h):
        return torch.randn((1, w * h // 256, 128), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))

    # the model ------------------------------------------------------------------------------------------------------------

    def clock(self, w, h, steps):
        """Ideogram's own times for a number of steps: 0 = noise ... 1 = picture."""
        if (w, h, steps) not in self.clocks:
            schedule = get_schedule_for_resolution((h, w), known_mean=PRESET.mu, std=PRESET.std, alpha=PRESET.alpha)
            self.clocks[w, h, steps] = [float(schedule(x.unsqueeze(0)).item()) for x in make_step_intervals(steps)][::-1]
        return self.clocks[w, h, steps]

    def rotary(self, words, w, h):
        if (words, w, h) not in self.positions:
            y, x = torch.meshgrid(torch.arange(h // 16), torch.arange(w // 16), indexing="ij")
            text = torch.arange(words)[:, None].expand(words, 3)
            picture = torch.stack([torch.zeros_like(y).flatten(), y.flatten(), x.flatten()], 1) + 65536
            self.positions[words, w, h] = [p.to(DTYPE) for p in self.net.rotary_emb(torch.cat([text, picture])[None].cuda())]
        return self.positions[words, w, h]

    @torch.inference_mode()
    def direction(self, z, prompts, t, w, h):
        """Where the picture should go from here: one prediction per prompt, averaged by share. prompts = [(share, caption), ...]"""
        net, n, out, total = self.net, z.shape[1], 0, sum(share for share, _ in prompts if share > 0.02)
        when = F.silu(net.adaln_proj(net.t_embedding(torch.tensor([t], device="cuda").to(DTYPE)).unsqueeze(1)))
        for share, text in prompts:
            if share <= 0.02:
                continue
            words = self.caption(text)
            x, (cos, sin) = torch.cat([words, net.input_proj(z.to(DTYPE)) + self.is_picture], 1), self.rotary(words.shape[1], w, h)
            for layer in net.layers:
                x = layer(x, None, cos, sin, when)
            out = out + share / total * net.final_layer(x[:, -n:], c=when).float()
        return out

    @torch.inference_mode()
    def paint(self, prompts, w, h, steps=12, seed=1):
        """A picture from nothing."""
        z, clock = self.noise(seed, w, h), self.clock(w, h, steps)
        for a, b in zip(clock, clock[1:]):
            z = z + self.direction(z, prompts, a, w, h) * (b - a)
        return self.decode(z, w, h)

    @torch.inference_mode()
    def repaint(self, picture, prompts, w, h, start, steps=12, seed=1, unknown=None):
        """The picture noised back to time `start` and painted from there.

        `unknown` marks places that were never painted. They start from pure noise while the known part is held on its path; from `start` on everything settles together."""
        z0, noise = self.encode(picture), self.noise(seed, w, h)
        z = start * z0 + (1 - start) * noise
        if unknown is not None:
            new = (F.interpolate(torch.from_numpy(unknown)[None, None].cuda(), (h // 16, w // 16), mode="area").flatten(2).transpose(1, 2) > 0.02).float()
            z, early = noise, [t for t in self.clock(w, h, 7) if t < start - 0.03] + [start]      # finding a layout needs no fine clock
            for a, b in zip(early, early[1:]):
                z = z + (new * self.direction(z, prompts, a, w, h) + (1 - new) * (z0 - noise)) * (b - a)
        late = [start] + [t for t in self.clock(w, h, steps) if t > start + 0.02]
        for a, b in zip(late, late[1:]):
            z = z + self.direction(z, prompts, a, w, h) * (b - a)
        return self.decode(z, w, h)

    @staticmethod
    def broad(z, w, h, width=0.8):
        """The broad shapes and colours of a picture without its texture: a blur over neighbouring tokens."""
        reach = 2
        weight = torch.exp(-torch.arange(-reach, reach + 1, device=z.device).float() ** 2 / (2 * width ** 2))
        weight = (weight / weight.sum()).expand(128, 1, 1, -1)
        grid = F.pad(z.transpose(1, 2).view(1, 128, h // 16, w // 16), (reach,) * 4, mode="replicate")
        return F.conv2d(F.conv2d(grid, weight, groups=128), weight.transpose(2, 3), groups=128).flatten(2).transpose(1, 2)

    @torch.inference_mode()
    def refine(self, picture, shape, prompts, w, h, start, steps=12, seed=1, until=0.7):
        """The last steps only, with the broad shapes held to those of `shape`: the model adds texture but moves nothing."""
        clock = [start] + [t for t in self.clock(w, h, steps) if t > start + 0.05]
        z, wanted = start * self.encode(picture) + (1 - start) * self.noise(seed, w, h), self.broad(self.encode(shape), w, h)
        for a, b in zip(clock, clock[1:]):
            v = self.direction(z, prompts, a, w, h)
            if a < until:
                v = v + (wanted - self.broad(z + (1 - a) * v, w, h)) / (1 - a)
            z = z + v * (b - a)
        return self.decode(z, w, h)
