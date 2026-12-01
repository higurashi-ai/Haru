"""The backbone must keep its state between calls: a prompt then one frame at a time."""

import torch

from haru.config import HaruConfig
from haru.models.haru import HaruModel

TINY = {
    "dtype": "float32",
    "lm": {
        "vocab_size": 512,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "attn_output_gate": True,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "rope_parameters": {"rope_theta": 10_000_000, "partial_rotary_factor": 0.25, "rope_type": "default"},
    },
    "codec": {"base_channels": 4, "encoder_depths": [1, 1, 1, 1, 1, 1, 2], "decoder_depths": [2, 1, 1, 1, 1, 1, 1]},
    "head": {"hidden_size": 64, "num_layers": 2},
}


def test_steps_continue_from_the_cache():
    torch.manual_seed(0)
    model = HaruModel(HaruConfig.from_dict(TINY)).eval()
    embeddings = torch.randn(1, 6, 64)
    with torch.no_grad():
        whole = model(embeddings, model.new_cache())
        cache = model.new_cache()
        prompt = model(embeddings[:, :5], cache)
        step = model(embeddings[:, 5:], cache)
    assert cache.get_seq_length() == 6
    torch.testing.assert_close(torch.cat([prompt, step], dim=1), whole, rtol=1e-4, atol=1e-4)
