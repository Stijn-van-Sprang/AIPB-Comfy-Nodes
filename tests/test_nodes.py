import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


def load_node():
    dependencies = {
        name: MagicMock()
        for name in ("comfy", "comfy.comfy_types", "cv2", "PIL", "folder_paths", "torch", "numpy")
    }
    spec = importlib.util.spec_from_file_location(
        "vrll_ai_photobooth_test", Path(__file__).resolve().parents[1] / "vrll_ai_photobooth.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.module = load_node()

    def test_random_int_preserves_bounds_and_reexecutes(self):
        node = self.module.NODE_CLASS_MAPPINGS["RandomInt"]()
        with patch.object(self.module.random, "randint", return_value=4) as randint:
            self.assertEqual(node.generate(7, 2), (4,))
        randint.assert_called_once_with(2, 7)
        self.assertTrue(math.isnan(node.IS_CHANGED(2, 7)))
        self.assertEqual(self.module.NODE_DISPLAY_NAME_MAPPINGS["RandomInt"], "AIP random integer")

    def test_reference_image_reuses_decoder_without_mask(self):
        node = self.module.NODE_CLASS_MAPPINGS["PromptReferenceImage"]()
        with patch.object(self.module.AIPInputImage, "decodebase64Source", return_value=("image", "mask")) as decode:
            self.assertEqual(node.decodebase64Source("data", "fallback"), ("image",))
        decode.assert_called_once_with("data", "fallback")
        self.assertFalse(node.OUTPUT_NODE)
        self.assertEqual(node.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(
            self.module.NODE_DISPLAY_NAME_MAPPINGS["PromptReferenceImage"], "VRLL prompt Reference Image"
        )


if __name__ == "__main__":
    unittest.main()
