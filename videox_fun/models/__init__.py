# Reduced version of the upstream file `videox_fun/models/__init__.py` of VideoX-Fun
# (https://github.com/aigc-apps/VideoX-Fun, commit 4a86483cc2fca7bd146108382a139e1ddc4ecdbc,
# Apache-2.0).
#
# Changes with respect to upstream (deletions only, the remaining lines are unchanged):
#   * removed the imports of every model that is not shipped in this repository, together
#     with the `diffusers` / `transformers` classes that upstream re-exports next to them;
#   * removed the optional `paifuser` acceleration block.

from .wan_text_encoder import WanT5EncoderModel
from .wan_transformer3d import (Wan2_2Transformer3DModel, WanRMSNorm,
                                WanSelfAttention, WanTransformer3DModel)
from .wan_vae import AutoencoderKLWan, AutoencoderKLWan_
