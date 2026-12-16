import mlx.nn as nn

from ..base import InputEmbeddingsFeatures
from ..switch_layers import stack_expert_projection
from .config import ModelConfig
from .language import LanguageModel


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.model.embed_tokens(input_ids)
        )

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        return self.language_model(input_ids, cache=cache, **kwargs)

    def sanitize(self, weights):
        weights = {
            key if key.startswith("language_model.") else f"language_model.{key}": value
            for key, value in weights.items()
        }
        for i in range(
            self.config.first_k_dense_replace, self.config.num_hidden_layers
        ):
            prefix = f"language_model.model.layers.{i}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    f"{prefix}.experts",
                    proj,
                    f"{prefix}.switch_mlp.{proj}",
                    self.config.n_routed_experts,
                )
        return weights

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()
