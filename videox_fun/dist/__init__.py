# Reduced version of the upstream file `videox_fun/dist/__init__.py` of VideoX-Fun
# (https://github.com/aigc-apps/VideoX-Fun, commit 4a86483cc2fca7bd146108382a139e1ddc4ecdbc,
# Apache-2.0).
#
# Changes with respect to upstream (deletions only, the remaining lines are unchanged):
#   * removed the imports of the multi-GPU helpers of models that are not shipped in this
#     repository;
#   * removed the optional `paifuser` acceleration block.

from .fuser import (get_sequence_parallel_rank,
                    get_sequence_parallel_world_size, get_sp_group,
                    get_world_group, init_distributed_environment,
                    initialize_model_parallel, sequence_parallel_all_gather,
                    sequence_parallel_chunk, set_multi_gpus_devices,
                    xFuserLongContextAttention)
from .wan_xfuser import usp_attn_forward, usp_attn_s2v_forward
