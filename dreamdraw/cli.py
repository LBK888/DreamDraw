"""Command line: `python -m dreamdraw studio` or `python -m dreamdraw generate "a teddy bear"`."""
import argparse
import json
from pathlib import Path


def build_engine(args):
    from .engine import DreamDraw
    from .hub import resolve_model
    if args.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('--device cuda was given, but PyTorch sees no CUDA GPU')
    folder = resolve_model(args.model, args.revision)
    print(f'Loading {folder} on {args.device} ...', flush=True)
    return DreamDraw(folder, device=args.device, threads=args.threads, fit_frame=False if args.no_fit_frame else None)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m dreamdraw', description='DreamDraw: text to layered vector illustration.')
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--model', help='model folder or Hugging Face repository id (default: the released model)')
    common.add_argument('--revision', help='Hub revision (branch, tag or commit) when --model is a repository id')
    common.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], help='cpu (default) or cuda')
    common.add_argument('--threads', type=int, help='CPU threads (default: up to 8)')
    common.add_argument('--no-fit-frame', action='store_true',
                        help='do not scale a chosen drawing that runs off the canvas back into it (on by default)')
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('studio', parents=[common], help='start the local web studio')
    s.add_argument('--port', type=int, help='local port (default 8765, or a free one if 8765 is taken)')
    s.add_argument('--no-browser', action='store_true', help='do not open a browser window')
    g = sub.add_parser('generate', parents=[common], help='draw one prompt and write an SVG')
    g.add_argument('prompt', help='English prompt, e.g. "a teddy bear"')
    g.add_argument('-o', '--out', default='dreamdraw.svg', help='output SVG (a .json with the drawing is written next to it)')
    g.add_argument('--seed', default='1')
    g.add_argument('--steps', type=int, help='ODE steps (default 60)')
    g.add_argument('--cfg', type=float, help='classifier-free guidance (default 6)')
    g.add_argument('--candidates', type=int, help='candidates ranked by CLIP (default 4)')
    g.add_argument('--level', type=int, choices=[0, 1, 2], help='detail level: 0 simple, 1 medium, 2 detailed (default: from the text)')
    args = parser.parse_args(argv)
    engine = build_engine(args)
    if args.command == 'studio':
        from .studio.server import serve
        serve(engine, args.port, open_browser=not args.no_browser)
        return
    drawing, svg, timing = engine.generate(args.prompt, args.seed, args.steps, cfg=args.cfg,
                                           candidates=args.candidates, level=args.level)
    out = Path(args.out)
    out.write_text(svg, encoding='utf-8')
    out.with_suffix('.json').write_text(json.dumps(drawing.to_dict(), ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{out}: {len(drawing.paths)} paths, {timing["pipeline_ms"]/1000:.1f} s')
