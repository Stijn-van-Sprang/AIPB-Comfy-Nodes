from comfy.comfy_types import IO, ComfyNodeABC, InputTypeDict
import sys
import os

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
        if not data:  # Covers both None and empty string cases
            mask = torch.ones_like(image[:, 0, :, :], dtype=torch.float32)  # Ensure mask shape is correct
            return image, mask.unsqueeze(0)  # Maintain output structure
        # Remove the data:image/png;base64, prefix if it exists
        if data.startswith("data:image/png;base64,"):
            data = data[len("data:image/png;base64,"):]
            
        nparr = np.frombuffer(base64.b64decode(data), np.uint8)

        result = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        channels = cv2.split(result)
        if len(channels) > 3:
            mask = channels[3].astype(np.float32) / 255.0
            mask = torch.from_numpy(mask)
        else:
            mask = torch.ones(channels[0].shape, dtype=torch.float32, device="cpu")

        result = self.convert_color(result)
        result = result.astype(np.float32) / 255.0
        image = torch.from_numpy(result)[None,]
        return image, mask.unsqueeze(0)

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
    "SaveResultPB": AIPExport,
    "SaveResultPBModule2": AIPExportModule2,
    "SaveResultPBModule1": AIPExportModule1
}
 
# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "UserPrompt": "AIP user prompt",
    "InputImage": "AIP input image",
    "SaveResultPB": "AIP result picture export",
    "SaveResultPBModule2": "AIP result Module2 export",
    "SaveResultPBModule1": "AIP result Module1 export"
}
