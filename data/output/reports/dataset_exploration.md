# Dataset exploration

Offsets use the exclusive end convention: `text[first_character_index:last_character_index]`. Text uses UTF-8 replacement decoding and preserves newlines.

## Question files

| Dataset | Kind | Questions | Avg question characters | Avg sources/question |
|---|---|---:|---:|---:|
| `data/datasets/AnsweredQuestions/dataset_code_public.json` | code, answered | 99 | 97.0 | 1.0 |
| `data/datasets/AnsweredQuestions/dataset_docs_public.json` | docs, answered | 100 | 79.9 | 1.0 |
| `data/datasets/UnansweredQuestions/dataset_code_public.json` | code, unanswered | 99 | 97.0 | n/a |
| `data/datasets/UnansweredQuestions/dataset_docs_public.json` | docs, unanswered | 100 | 79.9 | n/a |

## Answered source spans

Answered questions: **199**; sources: **199**.

Sources per answered question: `1` 199; average **1.0**.

Span length: min **12**, median **946**, 90th percentile **1812**, max **1997** characters.

| Span characters | Sources |
|---|---:|
| 0–0 | 0 |
| 1–100 | 6 |
| 101–250 | 9 |
| 251–500 | 20 |
| 501–1000 | 84 |
| 1001–1500 | 42 |
| 1501–2000 | 38 |
| 2001+ | 0 |

## Answer source locations

The top-level folder is the first folder below `data/raw/<corpus version>/`.

### all

Extensions: `.py` 99, `.md` 97, `.txt` 3.

Top-level folders: `vllm` 99, `docs` 95, `[root]` 5.

### docs

Extensions: `.md` 97, `.txt` 3.

Top-level folders: `docs` 95, `[root]` 5.

### code

Extensions: `.py` 99.

Top-level folders: `vllm` 99.

## Ten random answered examples

Random seed: `42`; sampled without replacement.

### 1. What model architectures does vLLM support for GPT-2 models?

Dataset answer: vLLM supports GPT-2 models through the `GPT2LMHeadModel` architecture, including variants like `gpt2` and `gpt2-xl`, with support for LoRA adapters and quantization as documented in the supported models list.

Source: `data/raw/vllm-0.10.1/docs/models/supported_models.md` `[16232:18112]` (1880 characters)

<pre>
| `Glm4ForCausalLM` | GLM-4-0414 | `zai-org/GLM-4-32B-0414`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `Glm4MoeForCausalLM` | GLM-4.5 | `zai-org/GLM-4.5`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `GPT2LMHeadModel` | GPT-2 | `gpt2`, `gpt2-xl`, etc. | | ✅︎ | ✅︎ |
| `GPTBigCodeForCausalLM` | StarCoder, SantaCoder, WizardCoder | `bigcode/starcoder`, `bigcode/gpt_bigcode-santacoder`, `WizardLM/WizardCoder-15B-V1.0`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `GPTJForCausalLM` | GPT-J | `EleutherAI/gpt-j-6b`, `nomic-ai/gpt4all-j`, etc. | | ✅︎ | ✅︎ |
| `GPTNeoXForCausalLM` | GPT-NeoX, Pythia, OpenAssistant, Dolly V2, StableLM | `EleutherAI/gpt-neox-20b`, `EleutherAI/pythia-12b`, `OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5`, `databricks/dolly-v2-12b`, `stabilityai/stablelm-tuned-alpha-7b`, etc. | | ✅︎ | ✅︎ |
| `GptOssForCausalLM` | GPT-OSS | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | | | ✅︎ |
| `GraniteForCausalLM` | Granite 3.0, Granite 3.1, PowerLM | `ibm-granite/granite-3.0-2b-base`, `ibm-granite/granite-3.1-8b-instruct`, `ibm/PowerLM-3b`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `GraniteMoeForCausalLM` | Granite 3.0 MoE, PowerMoE | `ibm-granite/granite-3.0-1b-a400m-base`, `ibm-granite/granite-3.0-3b-a800m-instruct`, `ibm/PowerMoE-3b`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `GraniteMoeHybridForCausalLM` | Granite 4.0 MoE Hybrid | `ibm-granite/granite-4.0-tiny-preview`, etc. | ✅︎ | ✅︎ | ✅︎ |
| `GraniteMoeSharedForCausalLM` | Granite MoE Shared | `ibm-research/moe-7b-1b-active-shared-experts` (test model) | ✅︎ | ✅︎ | ✅︎ |
| `GritLM` | GritLM | `parasail-ai/GritLM-7B-vllm`. | ✅︎ | ✅︎ | |
| `Grok1ModelForCausalLM` | Grok1 | `hpcai-tech/grok-1`. | ✅︎ | ✅︎ | ✅︎ |
| `HunYuanDenseV1ForCausalLM` | Hunyuan-7B-Instruct-0124 | `tencent/Hunyuan-7B-Instruct-0124` | ✅︎ | | ✅︎ |
| `HunYuanMoEV1ForCausalLM` | Hunyuan-80B-A13B | `tencent/Hunyuan-A13B-Instruct`, `tencent/Hunyuan-A13B-Pretrain`, `tencent/Hunyuan-A13B-Instruct-FP8`, etc. | ✅︎ | | ✅︎ |
</pre>

### 2. What hyperparameters must be shared across all layers in vLLM's FlashInfer backend according to infer_global_hyperparameters?

Dataset answer: The FlashInfer backend requires all layers to share the same values for three hyperparameters: `window_left`, `logits_soft_cap`, and `sm_scale`.

Source: `data/raw/vllm-0.10.1/vllm/v1/attention/backends/utils.py` `[11063:11792]` (729 characters)

<pre>
def infer_global_hyperparameters(
        per_layer_params: dict[str, PerLayerParameters]) -&gt; PerLayerParameters:
    &quot;&quot;&quot;
    Currently, FlashInfer backend other than trtllm-gen 
    only support models in which all layers share
    the same values for the following hyperparameters:
    - `window_left`
    - `logits_soft_cap`
    - `sm_scale`

    So this function asserts that all layers share the same values for these
    hyperparameters and returns the global values.
    &quot;&quot;&quot;

    assert len(per_layer_params) &gt; 0, &quot;No attention layers found in the model.&quot;

    param_sets = list(per_layer_params.values())
    global_params = param_sets[0]

    # trtllm attention doesn&#x27;t need global hyper params so disable the check
    
</pre>

### 3. What is the default timeout value for vLLM RPC operations?

Dataset answer: The default RPC timeout is determined by the VLLM_RPC_TIMEOUT environment variable, which is imported from vllm.envs in the multiprocessing client module.

Source: `data/raw/vllm-0.10.1/vllm/engine/multiprocessing/client.py` `[1658:2238]` (580 characters)

<pre>
from vllm.engine.protocol import EngineClient
# yapf: enable
from vllm.envs import VLLM_RPC_TIMEOUT
from vllm.inputs import PromptType
from vllm.inputs.preprocess import InputPreprocessor
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.tokenizer_group import init_tokenizer_from_configs
from vllm.utils import Device

logger = init_logger(__name__)



</pre>

### 4. Where can I find a complete example of structured outputs in vLLM online serving?

Dataset answer: A full example of structured outputs for online serving can be found in the vLLM documentation at examples/online_serving/structured_outputs.md.

Source: `data/raw/vllm-0.10.1/docs/features/structured_outputs.md` `[5461:5535]` (74 characters)

<pre>
See also: [full example](../examples/online_serving/structured_outputs.md)
</pre>

### 5. What is the default value for engine_id when creating connectors in MultiKVConnector?

Dataset answer: The default value for engine_id is `vllm_config.kv_transfer_config.engine_id`, retrieved using `ktc.get("engine_id", vllm_config.kv_transfer_config.engine_id)` in the MultiKVConnector.__init__ method.

Source: `data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py` `[1385:2495]` (1110 characters)

<pre>
def __init__(self, vllm_config: &quot;VllmConfig&quot;, role: KVConnectorRole):
        super().__init__(vllm_config=vllm_config, role=role)
        self._connectors: list[KVConnectorBase_V1] = []
        ktcs = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            &quot;connectors&quot;)
        assert ktcs is not None
        for ktc in ktcs:
            temp_config = copy.copy(vllm_config)
            engine_id = ktc.get(&quot;engine_id&quot;,
                                vllm_config.kv_transfer_config.engine_id)
            temp_config.kv_transfer_config = KVTransferConfig(
                **ktc, engine_id=engine_id)
            self._connectors.append(
                KVConnectorFactory.create_connector(temp_config, role))

        # A mapping from request id to the index of the connector chosen to
        # load the request from (if any).
        self._requests_to_connector: dict[str, int] = {}

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request. Not needed for async loads since we only allow
        # a single connector to load.
        
</pre>

### 6. What are the supported spatial pooling modes in LlavaNextVideoPooler?

Dataset answer: The LlavaNextVideoPooler supports two spatial pooling modes: "average" (which uses nn.AvgPool2d) and "max" (which uses nn.MaxPool2d). Any other mode will raise a ValueError.

Source: `data/raw/vllm-0.10.1/vllm/model_executor/models/llava_next_video.py` `[7324:8148]` (824 characters)

<pre>
# adopted from transformers modeling_llava_next_video.py
class LlavaNextVideoPooler(nn.Module):

    def __init__(self, config: LlavaNextVideoConfig):
        super().__init__()

        mode = config.spatial_pool_mode
        stride = config.spatial_pool_stride
        image_size = config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.image_size = image_size // patch_size**2

        if mode == &quot;average&quot;:
            self.pool = nn.AvgPool2d(kernel_size=stride, stride=stride)
        elif mode == &quot;max&quot;:
            self.pool = nn.MaxPool2d(kernel_size=stride, stride=stride)
        else:
            # TODO: Support Conv2d pooling layer, need to load weights
            raise ValueError(
                f&quot;Unknown pooling mode: {mode}. Expected [`average`, `max`]&quot;)

    
</pre>

### 7. What happens when the residual parameter is None in Gemma2DecoderLayer's forward method?

Dataset answer: When residual is None, it is set to the input hidden_states value, and then hidden_states is passed through the input_layernorm. This differs from the non-None case where both hidden_states and residual are processed together by the input_layernorm.

Source: `data/raw/vllm-0.10.1/vllm/model_executor/models/gemma2.py` `[8807:9692]` (885 characters)

<pre>
def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -&gt; tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states, residual = self.pre_feedforward_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return hidden_states, residual



</pre>

### 8. What happens if you try to call patch_tensor_parallel_group when the tensor parallel state is already patched?

Dataset answer: The function raises an AssertionError with the message "Should not call when it's already patched" because it checks `assert not _TP_STATE_PATCHED` at the beginning.

Source: `data/raw/vllm-0.10.1/vllm/distributed/parallel_state.py` `[47759:48757]` (998 characters)

<pre>
@contextmanager
def patch_tensor_parallel_group(tp_group: GroupCoordinator):
    &quot;&quot;&quot;Patch the tp group temporarily until this function ends.

    This method is for draft workers of speculative decoding to run draft model
    with different tp degree from that of target model workers.

    Args:
        tp_group (GroupCoordinator): the tp group coordinator
    &quot;&quot;&quot;
    global _TP_STATE_PATCHED
    assert not _TP_STATE_PATCHED, &quot;Should not call when it&#x27;s already patched&quot;

    _TP_STATE_PATCHED = True
    old_tp_group = get_tp_group()
    global _TP
    _TP = tp_group
    try:
        yield
    finally:
        # restore the original state
        _TP_STATE_PATCHED = False
        _TP = old_tp_group


def get_tensor_model_parallel_world_size():
    &quot;&quot;&quot;Return world size for the tensor model parallel group.&quot;&quot;&quot;
    return get_tp_group().world_size


def get_tensor_model_parallel_rank():
    &quot;&quot;&quot;Return my rank for the tensor model parallel group.&quot;&quot;&quot;
    return get_tp_group().rank_in_group



</pre>

### 9. What OpenAI APIs are supported by vLLM's OpenAI-compatible server?

Dataset answer: vLLM's OpenAI-compatible server supports the Completions API and Chat API (including Chat Completions API with Vision and Audio parameters). Both APIs are compatible with OpenAI's respective APIs and can be accessed using the official OpenAI Python client.

Source: `data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md` `[7569:9381]` (1812 characters)

<pre>
## API Reference

[](){ #completions-api }

### Completions API

Our Completions API is compatible with [OpenAI&#x27;s Completions API](https://platform.openai.com/docs/api-reference/completions);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

Code example: &lt;gh-file:examples/online_serving/openai_completion_client.py&gt;

#### Extra parameters

The following [sampling parameters][sampling-params] are supported.

??? code

    ```python
    --8&lt;-- &quot;vllm/entrypoints/openai/protocol.py:completion-sampling-params&quot;
    ```

The following extra parameters are supported:

??? code

    ```python
    --8&lt;-- &quot;vllm/entrypoints/openai/protocol.py:completion-extra-params&quot;
    ```

[](){ #chat-api }

### Chat API

Our Chat API is compatible with [OpenAI&#x27;s Chat Completions API](https://platform.openai.com/docs/api-reference/chat);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

We support both [Vision](https://platform.openai.com/docs/guides/vision)- and
[Audio](https://platform.openai.com/docs/guides/audio?audio-generation-quickstart-example=audio-in)-related parameters;
see our [Multimodal Inputs](../features/multimodal_inputs.md) guide for more information.

- *Note: `image_url.detail` parameter is not supported.*

Code example: &lt;gh-file:examples/online_serving/openai_chat_completion_client.py&gt;

#### Extra parameters

The following [sampling parameters][sampling-params] are supported.

??? code

    ```python
    --8&lt;-- &quot;vllm/entrypoints/openai/protocol.py:chat-completion-sampling-params&quot;
    ```

The following extra parameters are supported:

??? code

    ```python
    --8&lt;-- &quot;vllm/entrypoints/openai/protocol.py:chat-completion-extra-params&quot;
    ```

[](){ #embeddings-api }
</pre>

### 10. What is the default value for mlp_bias in ExaoneGatedMLP initialization?

Dataset answer: The default value for mlp_bias is False, as specified in the getattr call: `getattr(config, "mlp_bias", False)`.

Source: `data/raw/vllm-0.10.1/vllm/model_executor/models/exaone.py` `[9739:10720]` (981 characters)

<pre>
self.attn = ExaoneBlockAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(config, &quot;num_key_value_heads&quot;,
                                 config.num_attention_heads),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            cache_config=cache_config,
            prefix=f&quot;{prefix}.attn&quot;,
        )
        self.mlp = ExaoneGatedMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.activation_function,
            quant_config=quant_config,
            bias=getattr(config, &quot;mlp_bias&quot;, False),
            prefix=f&quot;{prefix}.mlp&quot;,
        )
        self.ln_1 = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        
</pre>

