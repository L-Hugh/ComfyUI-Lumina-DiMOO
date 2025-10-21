import os
import sys

import torch
import numpy as np
from PIL import Image

from transformers import AutoTokenizer
from diffusers import VQModel

from .config import SPECIAL_TOKENS
from .model import LLaDAForMultiModalGeneration
from .utils.image_utils import calculate_vq_params, add_break_line, decode_vq_to_image, encode_img_with_paint
from .utils.image_utils import encode_img_with_breaks, var_center_crop, generate_crop_size_list
from .generators.image_generation_generator import generate_image
from .generators.image_to_image_generator import generate_i2i
from .utils.prompt_utils import create_prompt_templates, generate_text_to_image_prompt, generate_image_to_image_prompt

MASK = SPECIAL_TOKENS["mask_token"]
NEW_LINE = SPECIAL_TOKENS["newline_token"]
BOA = SPECIAL_TOKENS["answer_start"]
EOA = SPECIAL_TOKENS["answer_end"]
BOI = SPECIAL_TOKENS["boi"]
EOI = SPECIAL_TOKENS["eoi"]


def comfy_image_to_pil(image_tensor):
    """
    ComfyUI IMAGE tensor: [B, H, W, C], float32 in [0,1]
    Return PIL.Image for the first image in batch.
    """
    if image_tensor is None:
        return None
    if not torch.is_tensor(image_tensor):
        raise TypeError("IMAGE must be a torch tensor [B,H,W,C]")
    img = image_tensor[0].clamp(0, 1)
    img = (img.cpu().numpy() * 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    return Image.fromarray(img)

def pil_to_comfy_image(img: Image.Image):
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    ten = torch.from_numpy(arr.astype(np.float32) / 255.0)  # [H,W,C]
    ten = ten.unsqueeze(0)  # [1,H,W,C]
    return ten


class LoadModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": ("STRING", {"default": "models/lumina_dimoo"}),
                "vae_ckpt": ("STRING", {"default": "models/lumina_dimoo"}),
            }
        }

    RETURN_TYPES = ("LUMINA_TOKENIZER", "LUMINA_MODEL", "LUMINA_VQ")
    RETURN_NAMES = ("tokenizer", "model", "vqvae")
    FUNCTION = "load"
    CATEGORY = "Lumina-DiMOO"

    def load(self, checkpoint, vae_ckpt):
        # tokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)

        # model (use remote code so class is correct under the hood)
        model = LLaDAForMultiModalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, device_map="auto",
        )
        # VQ-VAE
        vqvae = VQModel.from_pretrained(vae_ckpt, subfolder="vqvae")

        try:
            device0 = next(model.parameters()).device
            vqvae = vqvae.to(device0)
        except Exception:
            pass

        return (tokenizer, model, vqvae)


class ImageTokens_T2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "height": ("INT", {"default": 1024}),
                "width":  ("INT", {"default": 1024}),
            }
        }

    RETURN_TYPES = ("LUMINA_IMAGETOKENS_T2I",)
    RETURN_NAMES = ("image_tokens",)
    FUNCTION = "build"
    CATEGORY = "Lumina-DiMOO"

    def build(self, height, width):
        seq_len, newline_every, token_grid_height, token_grid_width = calculate_vq_params(height, width)
        img_mask_token = add_break_line([MASK] * seq_len, token_grid_height, token_grid_width, new_number = NEW_LINE)
        img_pred_token = [BOA] + [BOI] + img_mask_token + [EOI] + [EOA]
        image_tokens = {
            "seq_len": seq_len, "newline_every": newline_every,
            "height": height, "width": width,
            "img_pred_token": img_pred_token
        }
        return (image_tokens,)
    

class ImageTokens_Inpainting:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vqvae": ("LUMINA_VQ",),
                "image": ("IMAGE",),
                "mode": (["inpainting", "outpainting"], {"default": "inpainting"}),
                "mask_h_ratio": ("FLOAT", {"default": 0.5}),
                "mask_w_ratio": ("FLOAT", {"default": 0.5}),
            },
        }

    RETURN_TYPES = ("LUMINA_IMAGETOKENS_T2I",)
    RETURN_NAMES = ("image_tokens",)
    FUNCTION = "build"
    CATEGORY = "Lumina-DiMOO"

    def build(self, vqvae, image, mode, mask_h_ratio, mask_w_ratio):
        image_pil = comfy_image_to_pil(image)
        width, height = image_pil.size
        seq_len, newline_every, token_grid_height, token_grid_width = calculate_vq_params(height, width)
        img_mask_token, img_vis = encode_img_with_paint(image_pil, vqvae=vqvae, mask_h_ratio=mask_h_ratio, mask_w_ratio=mask_w_ratio, mask_mode=mode)
        img_pred_token = [BOA] + [BOI] + img_mask_token + [EOI] + [EOA]
        image_tokens = {
            "seq_len": seq_len, "newline_every": newline_every,
            "height": height, "width": width,
            "img_pred_token": img_pred_token
        }
        return (image_tokens,)


class ImageTokens_I2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vqvae": ("LUMINA_VQ",),
                "image": ("IMAGE",),
            },
            "optional": {
                "ref_image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("LUMINA_IMAGETOKENS_I2I",)
    RETURN_NAMES = ("image_tokens",)
    FUNCTION = "build"
    CATEGORY = "Lumina-DiMOO"

    def build(self, vqvae, image, ref_image=None):
        image_pil = comfy_image_to_pil(image)
        img = image_pil.convert("RGB")
        crop_size_list = generate_crop_size_list((512 // 32) ** 2, 32)
        img = var_center_crop(img, crop_size_list=crop_size_list)
        width, height = img.size
        input_img_token = encode_img_with_breaks(img, vqvae)

        if ref_image is not None:
            ref_image_pil = comfy_image_to_pil(ref_image)
            ref_img = ref_image_pil.convert("RGB")
            crop_size_list = generate_crop_size_list((512 // 32) ** 2, 32)
            ref_img = var_center_crop(ref_img, crop_size_list=crop_size_list)
            width, height = ref_img.size # use ref image size instead if both provided
            input_ref_img_token = encode_img_with_breaks(ref_img, vqvae)
        else:
            input_ref_img_token = None
        
        seq_len, newline_every, token_grid_height, token_grid_width = calculate_vq_params(height, width)
        # Build image mask predition
        img_mask_token = add_break_line([MASK] * seq_len, token_grid_height, token_grid_width, new_number = NEW_LINE)
        img_pred_token = [BOA] + [BOI] + img_mask_token + [EOI] + [EOA]
        
        image_tokens = {
            "seq_len": seq_len, "newline_every": newline_every,
            "height": height, "width": width,
            "img_pred_token": img_pred_token,
            "input_img_token": input_img_token,
            "input_ref_img_token": input_ref_img_token,
        }
        return (image_tokens,)


class PromptBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tokenizer": ("LUMINA_TOKENIZER",),
            "prompt": ("STRING", {"multiline": True, "default": "A striking photograph of a glass of orange juice on a wooden kitchen table, capturing a playful moment. The orange juice splashes out of the glass and forms the word \"Smile\" in a whimsical, swirling script just above the glass. The background is softly blurred, revealing a cozy, homely kitchen with warm lighting and a sense of comfort."}),
            "task": (["t2i", "inpainting", "outpainting", "hed_control", "depth_control", "openpose_control", "subject_driven", "edit_add", "edit_remove", "edit_replace", "edit_background", "edit_text_transfer", "image_ref_transfer", "canny_pred", "hed_pred", "depth_pred", "openpose_pred", "canny_control"], {"default": "t2i"}),
        }}

    RETURN_TYPES = ("LUMINA_TEXTTOKENS",)
    RETURN_NAMES = ("text_tokens",)
    FUNCTION = "build"
    CATEGORY = "Lumina-DiMOO"

    def build(self, tokenizer, prompt, task):
        templates = create_prompt_templates()
        if task in ["t2i", "inpainting", "outpainting"]:
            input_prompt, uncon_prompt = generate_text_to_image_prompt(prompt, templates)
        else:
            input_prompt, uncon_prompt, _ = generate_image_to_image_prompt(prompt, task, templates)
        input_prompt_token = tokenizer(input_prompt)["input_ids"]
        uncon_prompt_token = tokenizer(uncon_prompt)["input_ids"]
        text_tokens = {
            "input_prompt_token": input_prompt_token, "uncon_prompt_token": uncon_prompt_token,
        }
        return (text_tokens,)


class Generator_T2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("LUMINA_MODEL",),
            "image_tokens": ("LUMINA_IMAGETOKENS_T2I",),
            "text_tokens": ("LUMINA_TEXTTOKENS",),
            "timesteps": ("INT", {"default": 64}),
            "cfg_scale": ("FLOAT", {"default": 4.0}),
            "temperature": ("FLOAT", {"default": 1.0}),
        },
        "optional": {
            "use_cache": ("BOOLEAN", {"default": False}),
            "cache_ratio": ("FLOAT", {"default": 0.9}),
            "warmup_ratio": ("FLOAT", {"default": 0.3}),
            "refresh_interval": ("INT", {"default": 5}),
        }}

    RETURN_TYPES = ("VQ_TOKENS",)
    RETURN_NAMES = ("vq_tokens",)
    FUNCTION = "sample"
    CATEGORY = "Lumina-DiMOO"

    def sample(self, model, image_tokens, text_tokens,
               timesteps, cfg_scale, temperature,
               use_cache=False, cache_ratio=0.9, warmup_ratio=0.3, refresh_interval=5):
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        prompt_ids = torch.tensor(text_tokens['input_prompt_token'] + image_tokens['img_pred_token'], device=device).unsqueeze(0)
        uncon_ids = torch.tensor(text_tokens['uncon_prompt_token'], device=device).unsqueeze(0)
        # image satrt index
        code_start = len(text_tokens['input_prompt_token']) + 2 

        vq_tokens = generate_image(
            model,
            prompt_ids,
            seq_len=image_tokens['seq_len'],
            newline_every=image_tokens['newline_every'],
            timesteps=timesteps,
            temperature=temperature,
            cfg_scale=cfg_scale,
            uncon_ids=uncon_ids,
            code_start=code_start,
            use_cache=use_cache,
            cache_ratio=cache_ratio,
            refresh_interval=refresh_interval,
            warmup_ratio=warmup_ratio
        )
        return ({"vq_tokens": vq_tokens, "height": image_tokens['height'], "width": image_tokens["width"]},)


class Generator_I2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("LUMINA_MODEL",),
            "image_tokens": ("LUMINA_IMAGETOKENS_I2I",),
            "text_tokens": ("LUMINA_TEXTTOKENS",),
            "timesteps": ("INT", {"default": 64}),
            "cfg_scale": ("FLOAT", {"default": 2.5}),
            "cfg_img": ("FLOAT", {"default": 4.0}),
            "temperature": ("FLOAT", {"default": 1.0}),
        }}

    RETURN_TYPES = ("VQ_TOKENS",)
    RETURN_NAMES = ("vq_tokens",)
    FUNCTION = "sample"
    CATEGORY = "Lumina-DiMOO"

    def sample(self, model, image_tokens, text_tokens,
               timesteps, cfg_scale, cfg_img, temperature,):
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if image_tokens['input_ref_img_token'] is not None:
            con_input = text_tokens['input_prompt_token'][:-1] + image_tokens['input_img_token'] + image_tokens['input_ref_img_token'] + text_tokens['input_prompt_token'][-1:]
            uncon_input_text = text_tokens['uncon_prompt_token'][:-1] + image_tokens['input_img_token'] + image_tokens['input_ref_img_token'] + text_tokens['uncon_prompt_token'][-1:]
        else:
            con_input = text_tokens['input_prompt_token'][:-1] + image_tokens['input_img_token'] + text_tokens['input_prompt_token'][-1:]
            uncon_input_text = text_tokens['uncon_prompt_token'][:-1] + image_tokens['input_img_token'] + text_tokens['uncon_prompt_token'][-1:]
        uncon_input_image = text_tokens['input_prompt_token']

        code_start = len(con_input) + 2 

        con_input = torch.tensor(con_input + image_tokens['img_pred_token'], device=device).unsqueeze(0)
        uncon_input_text = torch.tensor(uncon_input_text, device=device).unsqueeze(0)
        uncon_input_image = torch.tensor(uncon_input_image, device=device).unsqueeze(0)

        vq_tokens = generate_i2i(
            model,
            con_input,
            seq_len=image_tokens['seq_len'],
            newline_every=image_tokens['newline_every'],
            timesteps=timesteps,
            temperature=temperature,
            cfg_scale=cfg_scale,
            cfg_img=cfg_img,
            uncon_text=uncon_input_text,
            uncon_image=uncon_input_image,
            code_start=code_start
        )
        
        return ({"vq_tokens": vq_tokens, "height": image_tokens['height'], "width": image_tokens["width"]},)


class VQDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vq_tokens": ("VQ_TOKENS",),
            "vqvae": ("LUMINA_VQ",),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "decode"
    CATEGORY = "Lumina-DiMOO"

    def decode(self, vq_tokens, vqvae):
        H = int(vq_tokens["height"])
        W = int(vq_tokens["width"])

        out_img = decode_vq_to_image(
            vq_tokens["vq_tokens"],
            image_height=H,
            image_width=W,
            vqvae=vqvae,
        )
        if isinstance(out_img, Image.Image):
            img = out_img
        else:
            raise TypeError(f"decode_vq_to_image did not return a PIL.Image but {type(out_img)}")
        return (pil_to_comfy_image(img),)
    

# ---------- ComfyUI registration ----------
NODE_CLASS_MAPPINGS = {
    "LoadModel": LoadModel,
    "ImageTokens_T2I": ImageTokens_T2I,
    "ImageTokens_I2I": ImageTokens_I2I,
    "ImageTokens_Inpainting": ImageTokens_Inpainting,
    "PromptBuilder": PromptBuilder,
    "Generator_T2I": Generator_T2I,
    "Generator_I2I": Generator_I2I,
    "VQDecode": VQDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadModel": "LoadModel",
    "ImageTokens_T2I": "ImageTokensT2I",
    "ImageTokens_I2I": "ImageTokensI2I",
    "ImageTokens_Inpainting": "ImageTokensInpainting",
    "PromptBuilder": "PromptBuilder",
    "Generator_T2I": "GeneratorT2I",
    "Generator_I2I": "GeneratorI2I",
    "VQDecode": "VQDecode",
}
