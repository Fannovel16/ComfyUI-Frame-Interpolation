import torch
import typing
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import comfy.utils
from comfy.model_management import get_torch_device, free_memory, soft_empty_cache, throw_exception_if_processing_interrupted
from vfi_utils import InterpolationStateList

# Presets of rife.cpp, and its whole network on the whole picture
LEVELS = ["quality", "balanced", "smooth", "all/4"]


def load_rife_cpp():
    try:
        import rife
        rife.Interpolator.picture
    except (ImportError, AttributeError):
        raise RuntimeError("RIFE VFI (rife.cpp) needs the package rife-cpp 0.2.1 or newer")
    return rife


class RIFE_CPP_VFI:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "frames": ("IMAGE", ),
                "multiplier": ("INT", {"default": 2, "min": 1, "max": 1000}),
                "level": (LEVELS, {"default": "quality",
                                   "tooltip": "balanced and smooth are faster: the network sees a smaller picture and stops earlier. "
                                              "The frames always have the full size."}),
            },
            "optional": {
                "optional_interpolation_states": ("INTERPOLATION_STATES", )
            }
        }

    RETURN_TYPES = ("IMAGE", )
    FUNCTION = "vfi"
    CATEGORY = "ComfyUI-Frame-Interpolation/VFI"
    DESCRIPTION = "RIFE 4.25 lite through rife.cpp: Vulkan, for NVIDIA and AMD GPUs. Needs the package rife-cpp 0.2.1 or newer, which brings its model."

    def vfi(
        self,
        frames: torch.Tensor,
        multiplier: typing.Union[typing.SupportsInt, typing.List] = 2,
        level: typing.AnyStr = "quality",
        optional_interpolation_states: InterpolationStateList = None,
        **kwargs
    ):
        rife = load_rife_cpp()
        frames = frames[..., :3]
        n_pairs = len(frames) - 1
        # A list has one multiplier per pair, as in RIFE VFI
        if isinstance(multiplier, int):
            multipliers = [multiplier] * n_pairs
        else:
            multipliers = list(map(int, multiplier))[:n_pairs]
            multipliers += [2] * (n_pairs - len(multipliers))
        for i in range(n_pairs):
            if optional_interpolation_states is not None and optional_interpolation_states.is_frame_skipped(i):
                multipliers[i] = 1

        free_memory(2 * 1024 ** 3, get_torch_device())
        soft_empty_cache()  # rife.cpp cannot use what PyTorch keeps
        interpolator = rife.Interpolator(level=level, device=self.find_device(rife))
        out = torch.empty((sum(max(m, 1) for m in multipliers) + 1, *frames.shape[1:]), device="cpu")
        bar = comfy.utils.ProgressBar(len(out))
        n = 0
        last = interpolator.picture(frames[0])
        waiting = deque()
        with ThreadPoolExecutor(3) as threads:  # one frame is copied in while the GPU computes another
            for i, m in enumerate(multipliers):
                out[n] = frames[i]
                n += 1
                following = interpolator.picture(frames[i + 1])
                for step in range(1, m):
                    waiting.append(threads.submit(interpolator, last, following, step / m, out[n]))
                    n += 1
                    if len(waiting) > 3:
                        waiting.popleft().result()
                last = following
                bar.update_absolute(n)
                throw_exception_if_processing_interrupted()
            while waiting:
                waiting.popleft().result()
        out[n] = frames[-1]
        return (out, )

    @staticmethod
    def find_device(rife):
        """The GPU that ComfyUI uses, in the list of rife.cpp; None: its first one"""
        device = get_torch_device()
        if device.type != "cuda":
            return None
        uuid = str(getattr(torch.cuda.get_device_properties(device), "uuid", ""))
        return next((i for i, gpu in enumerate(rife.devices()) if gpu.uuid == uuid), None)
