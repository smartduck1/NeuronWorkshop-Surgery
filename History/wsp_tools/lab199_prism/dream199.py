"""Render one image from a user's brief or an original prompt sampled by Dory."""

from release199 import *
from art199 import compose
from paint193 import save_image
import argparse

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("brief", nargs="?")
    cli.add_argument("--seed", type=int, default=199)
    args = cli.parse_args()
    m = release()
    args.folder.mkdir()
    torch.manual_seed(args.seed)
    text = args.brief or compose(m)
    rgb, description = m.dream(text, args.seed)
    save_image(rgb, args.folder / "dream.png")
    write(
        args.folder / "description.json",
        dict(author="user" if args.brief else "Dory", **description),
    )
    print(text)
