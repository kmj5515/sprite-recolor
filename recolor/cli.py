"""Command line.

  python -m recolor.cli analyze image.png
  python -m recolor.cli apply image.png --src "#FDE28A" --dst "#FFFFFF" [--chroma-limit 15] [-o out.png]
  python -m recolor.cli recipe recipe.json a.png b.png c.gif [-o outdir]
"""
import argparse
from pathlib import Path

from .core import ImageData, Recipe, Rule, analyze_palette, recolor_file


def main():
    ap = argparse.ArgumentParser(prog="recolor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("image")
    a.add_argument("-k", type=int, default=10)

    b = sub.add_parser("apply")
    b.add_argument("image")
    b.add_argument("--src", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument("--tolerance", type=float, default=25)
    b.add_argument("--feather", type=float, default=15)
    b.add_argument("--chroma-limit", type=float, default=200)
    b.add_argument("--strength", type=float, default=1.0)
    b.add_argument("-o", "--out")

    c = sub.add_parser("recipe")
    c.add_argument("recipe")
    c.add_argument("images", nargs="+")
    c.add_argument("-o", "--outdir")

    args = ap.parse_args()
    if args.cmd == "analyze":
        for hx, share in analyze_palette(ImageData.open(args.image), k=args.k):
            print(f"{hx}  {share * 100:6.2f}%")
    elif args.cmd == "apply":
        rule = Rule(source=args.src, target=args.dst, tolerance=args.tolerance, feather=args.feather,
                    chroma_limit=args.chroma_limit, strength=args.strength)
        p = Path(args.image)
        out = Path(args.out) if args.out else p.parent / "recolor_output" / f"{p.stem}__{args.dst.lstrip('#')}{p.suffix}"
        recolor_file(p, out, [rule])
        Recipe(rules=[rule], name=out.stem, source_image=p.name).save(out.with_suffix(".json"))
        print(out)
    elif args.cmd == "recipe":
        rec = Recipe.load(args.recipe)
        for img in args.images:
            p = Path(img)
            outdir = Path(args.outdir) if args.outdir else p.parent / "recolor_output"
            out = outdir / f"{p.stem}__{rec.name}{p.suffix}"
            recolor_file(p, out, rec.rules)
            print(out)


if __name__ == "__main__":
    main()
