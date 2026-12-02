"""The language loader must not run a model whose weights did not load.

Covers: a matching state dict loads; a state dict whose key names don't match the
model raises instead of running on random weights; a corrupt model.safetensors raises
instead of falling back to another weight file in the same folder.
Uses a tiny randomly-initialised GPT-2 config and a local word-level tokenizer, so it
runs offline in well under a second.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import ephapsys.agent as agent_mod  # noqa: E402


def _make_agent():
    return agent_mod.TrustedAgent.__new__(agent_mod.TrustedAgent)


def _save_tiny_model(model_dir):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "hello": 1, "world": 2}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]").save_pretrained(model_dir)

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=16, n_embd=8, n_layer=1, n_head=2, bos_token_id=0, eos_token_id=0)
    model = GPT2LMHeadModel(cfg)
    model.save_pretrained(model_dir)
    return model


def _load(model_dir):
    return _make_agent()._ensure_language_model_loaded({"model_path": str(model_dir), "config": {}})


def test_matching_state_dict_loads(tmp_path):
    reference = _save_tiny_model(tmp_path)
    _, _, model, _, _ = _load(tmp_path)
    loaded = model.state_dict()
    assert "transformer.lambda_ecm" in loaded  # ECM installed by the loader, not in the checkpoint
    for name, value in reference.state_dict().items():
        assert torch.equal(loaded[name].float(), value.float()), name


def _rename_checkpoint_keys(model_dir):
    from safetensors.torch import load_file, save_file

    weights = model_dir / "model.safetensors"
    # e.g. a multimodal base checkpoint loaded into a text-only model: same tensors, other prefix
    renamed = {f"model.language_model.{k}": v.contiguous() for k, v in load_file(str(weights)).items()}
    save_file(renamed, str(weights), metadata={"format": "pt"})


def test_mismatched_key_names_raise(tmp_path):
    _save_tiny_model(tmp_path)
    _rename_checkpoint_keys(tmp_path)
    with pytest.raises(RuntimeError, match="do not match the model"):
        _load(tmp_path)


def _force_from_pretrained_path(monkeypatch):
    # No state dict -> the loader takes the model_cls.from_pretrained branch, the same
    # call used for configs that cannot go through from_config (e.g. Qwen 3.5).
    monkeypatch.setattr(agent_mod.TrustedAgent, "_load_model_state_dict", lambda self, d: None)


def test_from_pretrained_path_matching_loads(tmp_path, monkeypatch):
    reference = _save_tiny_model(tmp_path)
    _force_from_pretrained_path(monkeypatch)
    _, _, model, _, _ = _load(tmp_path)
    loaded = model.state_dict()
    for name, value in reference.state_dict().items():
        assert torch.equal(loaded[name].float(), value.float()), name


def test_from_pretrained_path_mismatched_key_names_raise(tmp_path, monkeypatch):
    _save_tiny_model(tmp_path)
    _rename_checkpoint_keys(tmp_path)
    _force_from_pretrained_path(monkeypatch)
    with pytest.raises(RuntimeError, match="do not match the model"):
        _load(tmp_path)


def test_corrupt_model_safetensors_does_not_fall_back(tmp_path):
    import shutil

    _save_tiny_model(tmp_path)
    weights = tmp_path / "model.safetensors"
    # A valid alternative weight file the old loader would silently fall back to.
    shutil.copy(weights, tmp_path / "base-00001-of-00001.safetensors")
    weights.write_bytes(weights.read_bytes()[:64])  # truncated download
    with pytest.raises(RuntimeError, match="could not be loaded"):
        _make_agent()._load_model_state_dict(str(tmp_path))


def test_ecm_parameters_are_not_counted():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model[0].register_parameter("lambda_ecm", torch.nn.Parameter(torch.zeros(2, 2)))
    # Only lambda_ecm missing: fully covered, no error.
    agent_mod.TrustedAgent._check_state_dict_coverage(model, ["0.lambda_ecm"], [], "x")
    with pytest.raises(RuntimeError, match="0/6 parameter values loaded"):
        agent_mod.TrustedAgent._check_state_dict_coverage(
            model, ["0.weight", "0.bias", "0.lambda_ecm"], ["other.weight"], "x"
        )


def test_coverage_is_weighted_by_parameter_size():
    # Four small tensors loaded, one large matrix missing: 4/5 tensors but 4/16388 values.
    model = torch.nn.Module()
    model.big = torch.nn.Parameter(torch.zeros(128, 128))
    for i in range(4):
        model.register_parameter(f"small{i}", torch.nn.Parameter(torch.zeros(1)))
    with pytest.raises(RuntimeError, match="4/16388 parameter values loaded"):
        agent_mod.TrustedAgent._check_state_dict_coverage(model, ["big"], [], "x")
    # Missing only the small tensors is a partial load (warning), not an error.
    agent_mod.TrustedAgent._check_state_dict_coverage(model, ["small0", "small1"], [], "x")


def test_tied_parameter_loaded_under_either_name_counts_once():
    model = torch.nn.Module()
    model.embed = torch.nn.Parameter(torch.zeros(10, 4))
    model.head = model.embed  # tied
    model.bias = torch.nn.Parameter(torch.zeros(4))
    agent_mod.TrustedAgent._check_state_dict_coverage(model, ["embed"], [], "x")
    with pytest.raises(RuntimeError, match="4/44 parameter values loaded"):
        agent_mod.TrustedAgent._check_state_dict_coverage(model, ["embed", "head"], [], "x")


def _sharded_dir_with_unrelated_weights(tmp_path):
    """A sharded checkpoint (no model.safetensors) plus an unrelated valid weight file."""
    import json
    import shutil

    _save_tiny_model(tmp_path)
    weights = tmp_path / "model.safetensors"
    shard = tmp_path / "model-00001-of-00001.safetensors"
    shutil.copy(weights, tmp_path / "aaa-other-checkpoint.safetensors")
    weights.rename(shard)
    from safetensors.torch import load_file

    index = {"metadata": {}, "weight_map": {k: shard.name for k in load_file(str(shard))}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return shard


def test_valid_sharded_index_loads(tmp_path):
    shard = _sharded_dir_with_unrelated_weights(tmp_path)
    from safetensors.torch import load_file

    state = _make_agent()._load_model_state_dict(str(tmp_path))
    assert set(state) == set(load_file(str(shard)))


@pytest.mark.parametrize("breakage", ["unreadable_index", "missing_shard", "corrupt_shard"])
def test_broken_sharded_index_does_not_fall_back(tmp_path, breakage):
    shard = _sharded_dir_with_unrelated_weights(tmp_path)
    if breakage == "unreadable_index":
        (tmp_path / "model.safetensors.index.json").write_text("{not json")
    elif breakage == "missing_shard":
        shard.unlink()
    else:
        shard.write_bytes(shard.read_bytes()[:64])
    with pytest.raises(RuntimeError, match="model.safetensors.index.json"):
        _make_agent()._load_model_state_dict(str(tmp_path))


def test_model_safetensors_preferred_over_index(tmp_path):
    # Staging layout: modulated model.safetensors plus the base checkpoint's index and shard.
    import json
    from safetensors.torch import load_file, save_file

    _save_tiny_model(tmp_path)
    base = {"model.language_model.x": torch.zeros(2)}
    save_file(base, str(tmp_path / "base-00001-of-00001.safetensors"))
    index = {"weight_map": {"model.language_model.x": "base-00001-of-00001.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    state = _make_agent()._load_model_state_dict(str(tmp_path))
    assert set(state) == set(load_file(str(tmp_path / "model.safetensors")))
