# Reduced version of the upstream file `videox_fun/utils/__init__.py` of VideoX-Fun
# (https://github.com/aigc-apps/VideoX-Fun, commit 4a86483cc2fca7bd146108382a139e1ddc4ecdbc,
# Apache-2.0).
#
# Changes with respect to upstream (deletions only, the remaining lines are unchanged):
#   * removed the imports of the utility modules that are not shipped in this repository
#     (samplers, schedulers, weight-quantisation, offloading and LoRA helpers);
#   * removed the optional `paifuser` acceleration block.

from .cfg_optimization import cfg_skip
from .utils import (calculate_dimensions, filter_kwargs, get_autocast_dtype,
                    get_image_latent, get_image_to_video_latent,
                    get_video_to_video_latent, save_videos_grid,
                    save_videos_with_audio_grid)
