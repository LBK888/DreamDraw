"""Finding the model: a local folder, or a Hugging Face Hub repository downloaded on first use."""
from pathlib import Path

# The released model on the Hugging Face Hub (config.json, model.safetensors, count_prior.safetensors, codec.npz).
DEFAULT_REPO = 'LBK888/DreamDraw'
FILES = ['config.json', 'model.safetensors', 'count_prior.safetensors', 'codec.npz']


def resolve_model(model=None, revision=None):
    """A folder with config.json is used as it is; anything else is a Hub repository id
    (default DEFAULT_REPO), downloaded once into the Hub cache."""
    if model and (Path(model)/'config.json').is_file():
        return Path(model)
    if model and Path(model).exists():
        raise ValueError(f'{model} has no config.json; is it a DreamDraw model folder?')
    from huggingface_hub import snapshot_download
    repo = model or DEFAULT_REPO
    print(f'Fetching the model from the Hugging Face Hub: {repo} (about 1.7 GB the first time)', flush=True)
    try:
        return Path(snapshot_download(repo, revision=revision, allow_patterns=FILES))
    except Exception as exc:
        raise SystemExit(f'Could not get the model from {repo}: {type(exc).__name__}: {exc}\n'
                         'Check the connection, or download the model folder yourself and pass --model <folder>.')
