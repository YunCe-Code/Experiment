"""Dataset path resolution independent of torch/torchvision imports."""
from pathlib import Path


def resolve_imagenet_root(root):
    root = Path(root).expanduser()
    if (root/'val').is_dir():
        return root/'val'
    if (root/'train').is_dir():
        raise ValueError(f'{root} contains train/ but no val/. Specify the validation ImageFolder with --data-root.')
    if not root.is_dir():
        raise FileNotFoundError(f'ImageNet directory does not exist: {root}')
    return root
