from comfy.comfy_types import IO, ComfyNodeABC, InputTypeDict
import sys
import os
import random

import cv2
from PIL import Image, ImageOps
import folder_paths
import torch
import numpy as np
from io import BytesIO
import base64
import time

# JPEG has no alpha channel. If the decoded image has one:
#   None          -> just drop it (safe default, ignores whatever the 4th channel holds)
#   (255, 255, 255) -> composite onto this RGB colour, only useful if alpha is real transparency
ALPHA_BACKGROUND = None


def tensor_to_pil(image):
    """Convert a ComfyUI image tensor [1, H, W, C] (floats 0-1) to an RGB PIL image.
    Handles grayscale (1 channel), RGB (3) and RGBA (4+) so JPEG saving never fails."""
    i = 255. * image.squeeze(0).cpu().numpy()
    arr = np.clip(i, 0, 255).astype(np.uint8)

    # Grayscale [H, W, 1] -> [H, W]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    # More than 3 channels: handle alpha
    if arr.ndim == 3 and arr.shape[-1] > 3:
        if ALPHA_BACKGROUND is not None and arr.shape[-1] == 4:
            rgba = Image.fromarray(arr, mode="RGBA")
            background = Image.new("RGB", rgba.size, ALPHA_BACKGROUND)
            background.paste(rgba, mask=rgba.split()[3])
            return background
        arr = arr[..., :3]

    return Image.fromarray(arr).convert("RGB")


class AIPPrompt:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": (IO.STRING, {
                    "multiline": True,
                    "dynamicPrompts": False,
                    "default": "",
                    "tooltip": "The user prompt. Filled in by the AI photobooth front end."
                }),
            }
        }

    RETURN_TYPES = (IO.STRING,)
    RETURN_NAMES = ("UserPrompt",)
    FUNCTION = "passthrough"
    CATEGORY = "VRLL/Ai Photobooth"

    def passthrough(self, text):
        return (text,)

class AIPInputImage:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "data":("STRING", {"tooltip": "This will contain the starting image from the AI photobooth front end"}),
                
            }, "optional": {
                "image": ("IMAGE", {"tooltip": "A placeholder image to test your generation with"}),
            }
        }
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("Image",)
    FUNCTION = "decodebase64Source"
    OUTPUT_NODE = True
    CATEGORY = "VRLL/Ai Photobooth"

    def convert_color(self, image):
        if len(image.shape) > 2 and image.shape[2] >= 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    

    def decodebase64Source(self, data, image=None):
        if not data:
            if image is not None:
                mask = torch.ones((image.shape[0], image.shape[1], image.shape[2]), dtype=torch.float32, device="cpu")
                return (image, mask)
            raise ValueError("AIPInputImage received empty data and no fallback image.")

        # Strip any data:<mime>;base64, header (png, jpeg, webp, etc.)
        if data.startswith("data:") and ";base64," in data:
            data = data.split(";base64,", 1)[1]

        raw_bytes = base64.b64decode(data)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        decoded = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ValueError("Failed to decode base64 image data with cv2.imdecode.")

        # Extract alpha channel if BGRA (4 channels); otherwise all-ones mask
        if decoded.ndim == 3 and decoded.shape[2] >= 4:
            alpha = decoded[:, :, 3].astype(np.float32) / 255.0
            mask = torch.from_numpy(alpha).unsqueeze(0)
        else:
            h, w = decoded.shape[:2]
            mask = torch.ones((1, h, w), dtype=torch.float32, device="cpu")

        # Convert BGR / BGRA / Grayscale -> RGB [H, W, 3]
        if decoded.ndim == 2:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
        elif decoded.shape[2] >= 4:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)
        return (tensor, mask)


class AIPPromptReferenceImage(AIPInputImage):
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "data": ("STRING", {"default": "", "tooltip": "Reference image supplied by the photobooth."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "A placeholder image for testing."}),
            },
        }

    def decodebase64Source(self, data, image=None):
        return (super().decodebase64Source(data, image)[0],)


class AIPRandomInt:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "min_value": ("INT", {
                    "default": 0,
                    "min": -0xffffffffffffffff,
                    "max": 0xffffffffffffffff,
                    "tooltip": "Lowest possible result (inclusive)."
                }),
                "max_value": ("INT", {
                    "default": 100,
                    "min": -0xffffffffffffffff,
                    "max": 0xffffffffffffffff,
                    "tooltip": "Highest possible result (inclusive)."
                }),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("Value",)
    FUNCTION = "generate"
    CATEGORY = "VRLL/Ai Photobooth"

    @classmethod
    def IS_CHANGED(s, min_value, max_value):
        # NaN forces ComfyUI to generate a new value for every queue.
        return float("nan")

    def generate(self, min_value, max_value):
        low, high = sorted((min_value, max_value))
        return (random.randint(low, high),)


class AIPExportBase:
    def __init__(self, output_dir, type, prefix_append="", compress_level=4):
        self.output_dir = output_dir
        self.type = type
        self.prefix_append = prefix_append
        self.compress_level = compress_level

    def save_image(self, image, filename_prefix, prompt=None, extra_pnginfo=None, args=None):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, image.shape[1], image.shape[0]
        )
        
        # Tensor -> RGB PIL image (alpha / grayscale handled in the helper)
        img = tensor_to_pil(image)

        # Set JPEG filename, replacing invalid characters with underscores
        sanitized_filename_prefix = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in filename_prefix)
        timestamp = int(time.time() * 1000)  # Use milliseconds for more uniqueness
        file = f"{sanitized_filename_prefix}_{counter:05}_{timestamp}.jpg"

        # Save as JPEG with 80% quality (no metadata)
        img.save(os.path.join(full_output_folder, file), format="JPEG", quality=80)

        result = {
            "filename": file,
            "subfolder": subfolder,
            "type": self.type
        }

        return {"ui": {"images": [result]}}

class AIPExport(AIPExportBase):
    def __init__(self):
        super().__init__(folder_paths.get_output_directory(), "output")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The resulting image to send to the Ai photobooth front-end."}),
            }
        }
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "SaveResultPB"
    OUTPUT_NODE = True
    CATEGORY = "VRLL/Ai Photobooth"

    def SaveResultPB(self, image, filename_prefix="VRLL_PB_Result", prompt=None, extra_pnginfo=None, args=None):
        filename_prefix = f"{filename_prefix}_Export"
        return self.save_image(image, filename_prefix, prompt, extra_pnginfo, args)

class AIPExportModule2(AIPExportBase):
    def __init__(self):
        super().__init__(folder_paths.get_output_directory(), "output")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The Controlnet image to send to the Ai photobooth front-end for the Module2."}),
                "ModuleTitle": ("STRING", {"tooltip": "Name of the module which will be shown in UI in Dutch"}),
                "ModuleTitleENG": ("STRING", {"tooltip": "Name of the module which will be shown in UI in English"})
            }
        }
    
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "SaveResultPBModule2"
    OUTPUT_NODE = True
    CATEGORY = "VRLL/Ai Photobooth"

    def SaveResultPBModule2(self, image, ModuleTitle, ModuleTitleENG, filename_prefix="VRLL_PB_Module2", prompt=None, extra_pnginfo=None, args=None):
        filename_prefix = f"{filename_prefix}_{ModuleTitle}_{ModuleTitleENG}"  # Include both Dutch and English titles
        return self.save_image(image, filename_prefix, prompt, extra_pnginfo, args)


class AIPExportModule1(AIPExportBase):
    def __init__(self):
        super().__init__(folder_paths.get_output_directory(), "output")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The resulting Module1 to send to the Ai photobooth front-end for the Module1 location."}),
                "ModuleTitle": ("STRING", {"tooltip": "Name of the module which will be shown in UI in Dutch"}),
                "ModuleTitleENG": ("STRING", {"tooltip": "Name of the module which will be shown in UI in English"})
            }
        }
    
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "SaveResultPBModule1"
    OUTPUT_NODE = True
    CATEGORY = "VRLL/Ai Photobooth"

    def SaveResultPBModule1(self, image, ModuleTitle, ModuleTitleENG, filename_prefix="VRLL_PB_Module1", prompt=None, extra_pnginfo=None, args=None):
        filename_prefix = f"{filename_prefix}_{ModuleTitle}_{ModuleTitleENG}"  # Include both Dutch and English titles
        return self.save_image(image, filename_prefix, prompt, extra_pnginfo, args)

# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "UserPrompt": AIPPrompt,
    "InputImage": AIPInputImage,
    "PromptReferenceImage": AIPPromptReferenceImage,
    "RandomInt": AIPRandomInt,
    "SaveResultPB": AIPExport,
    "SaveResultPBModule2": AIPExportModule2,
    "SaveResultPBModule1": AIPExportModule1
}
 
# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "UserPrompt": "AIP user prompt",
    "InputImage": "AIP input image",
    "PromptReferenceImage": "VRLL prompt Reference Image",
    "RandomInt": "AIP random integer",
    "SaveResultPB": "AIP result picture export",
    "SaveResultPBModule2": "AIP result Module2 export",
    "SaveResultPBModule1": "AIP result Module1 export"
}
