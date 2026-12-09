"""Opt-in LLaMA-Factory adapter matching the deployed native Qwen image processor.

Only loading/RGB conversion precedes the model processor. The original image
bytes are never rewritten. Pixel limits belong to the native smart resize,
not to a preliminary PIL resize. The vendor checkout remains unchanged.
"""
import copy
from types import MethodType

POLICY = 'native-qwen-single-resize-v1'
CONFIG_KEY = 'arm_image_processing_policy'


def _rgb_only(self, image, **kwargs):
    return image.convert('RGB')


def _native_mm_inputs(self, images, videos, audios, processor):
    if videos or audios:
        raise ValueError('This native benchmark adapter supports text and images only')
    if not images:
        return {}
    images = self._regularize_images(images)['images']
    return processor.image_processor(images, return_tensors='pt',
        min_pixels=processor.image_min_pixels, max_pixels=processor.image_max_pixels)


def native_config(config):
    """Install the versioned template adapter and return valid upstream arguments."""
    result = dict(config)
    policy = result.pop(CONFIG_KEY, None)
    if policy is None:
        return result
    if policy != POLICY or result['template'] not in ('qwen3_5', 'qwen3_5_nothink'):
        raise ValueError('Unknown native image policy/template')
    from llamafactory.data.template import TEMPLATES
    from llamafactory.data.mm_plugin import Qwen3VLPlugin
    name = result['template']
    original = TEMPLATES[name]
    if not isinstance(original.mm_plugin, Qwen3VLPlugin):
        raise ValueError('Pinned Qwen image plugin changed')
    template = copy.copy(original)
    plugin = copy.copy(original.mm_plugin)
    plugin._preprocess_image = MethodType(_rgb_only, plugin)
    plugin._get_mm_inputs = MethodType(_native_mm_inputs, plugin)
    template.mm_plugin = plugin
    TEMPLATES[name] = template
    return result
