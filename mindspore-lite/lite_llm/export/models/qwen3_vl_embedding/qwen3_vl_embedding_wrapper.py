# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3-VL-Embedding text-decoder NNRT wrapper (embedding task, deepstack inputs).

Wraps the ``language_model`` of a ``Qwen3VLForConditionalGeneration`` HF
model for the NNRT (Kirin NPU) ONNX *embedding* contract.  Differences vs the
generation wrappers (``qwen2_5`` / ``qwen3``), all realized through the base
class's additive hooks:

* **Task output**: no ``lm_head`` (``attach_lm_head=False``) — the graph
  returns the last-hidden-state row selected by ``lmhead_idx`` (last-token
  pooling; L2 normalization stays host-side) as output ``embedding``
  ``[1, hidden]``.
* **Module layout**: HF nests the text model at ``model.language_model``
  (``inner_model=hf_model.model.language_model``); the vision tower is
  exported as its own graph (``qwen3_vl_vision_wrapper``).
* **DeepStack**: K vision features (K =
  ``len(vision_config.deepstack_visual_indexes)``) enter as dense
  ``deepstack_embeds_{k}`` graph inputs and are added after decoder layers
  ``0..K-1`` (base ``NnrtDecoderCore`` loop; the host zero-fills non-image
  rows, matching HF's masked add).
* **MRoPE**: the graph keeps the standard ``rope_cos`` / ``rope_sin``
  ``[1, chunk, head_dim]`` inputs; the host precomputes per-token tables
  from the 4D position ids (text-only input shares the text arange).

Attention math is shared with Qwen3 (per-head ``q_norm`` / ``k_norm``), so
``Qwen3Attention`` is reused as-is.
"""

from models._base.nnrt_decoder_wrapper import NnrtDecoderWrapper
from models.qwen3.qwen3_wrapper import Qwen3Attention


class Qwen3VlEmbeddingNnrtWrapper(NnrtDecoderWrapper):
    """NNRT wrapper for the Qwen3-VL-Embedding text decoder (embedding task).

    The forward returns ``(embedding, out_key_0, out_val_0, ...)`` where
    ``embedding`` is the pooled hidden row picked by ``lmhead_idx`` (fp16;
    L2 normalization stays host-side).
    """

    attn_module = Qwen3Attention

    def __init__(self, hf_model, config, op_set=None, num_deepstack=0):
        """Build the wrapper over ``hf_model.model.language_model``.

        ``config`` is the *text* config (``Qwen3VLTextConfig``);
        ``num_deepstack`` is ``len(vision_config.deepstack_visual_indexes)``.
        """
        super().__init__(
            hf_model,
            config,
            op_set=op_set,
            inner_model=hf_model.model.language_model,
            attach_lm_head=False,
            num_deepstack=num_deepstack,
        )

    def forward(self, input_ids=None, valid_seq_len=None, lmhead_idx=None,
                rope_cos=None, rope_sin=None, inputs_embeds=None,
                attention_mask=None, past_key_values=None, deepstack_embeds=None):
        """NNRT embedding-contract forward (embedding lookup stays CPU-side)."""
        del input_ids  # NNRT: embedding lookup is CPU-side; inputs_embeds is required.
        hidden_states, presents = self.model(
            inputs_embeds, attention_mask, rope_cos, rope_sin,
            past_key_values, valid_seq_len, deepstack_embeds,
        )
        embedding = hidden_states[:, lmhead_idx]
        return (embedding, *presents)
