"""OpenCLIP ViT-B/32 (OpenAI weights): pooled + per-token text features for the flow, and
image features for ranking candidates by their own vector rendering."""
import torch
import torch.nn.functional as F


def load_clip(device='cpu', cache_dir=None):
    """Downloads the OpenAI CLIP weights from the Hugging Face Hub on first use (cache_dir=None:
    the Hub's default cache)."""
    import open_clip
    # OpenAI weights were trained with QuickGELU; plain 'ViT-B-32' would silently
    # run them with exact GELU and shift every embedding.
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32-quickgelu', pretrained='openai', device=device, cache_dir=cache_dir, weights_only=True)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer('ViT-B-32-quickgelu')


@torch.inference_mode()
def text_features(model, tokenizer, captions, device='cpu', max_len=64):
    """Returns pooled [B,512] (L2-normalized), tokens [B,max_len,512], mask [B,max_len].

    Token features are ln_final outputs up to and including EOT; captions longer
    than max_len-2 content tokens are rejected instead of silently truncated.
    """
    ids = tokenizer(captions).to(device)
    eot = ids.argmax(-1)
    if int(eot.max()) >= max_len:
        raise ValueError(f'Caption exceeds {max_len-2} CLIP tokens')
    cast = model.transformer.get_cast_dtype()
    x = model.token_embedding(ids).to(cast)+model.positional_embedding.to(cast)
    x = model.transformer(x, attn_mask=model.attn_mask)
    x = model.ln_final(x)
    pooled = x[torch.arange(len(x)), eot]@model.text_projection
    pos = torch.arange(ids.shape[1], device=device)[None]
    mask = pos <= eot[:, None]
    return F.normalize(pooled.float(), dim=-1), x[:, :max_len].float(), mask[:, :max_len]
