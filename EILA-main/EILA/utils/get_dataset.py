import os
import torch
from torchvision import datasets, transforms
from utils.data_paths import resolve_imagenet_root

def get_dataset(args):
    if args.dataset == 'imagenet':
        setattr(args, 'num_classes', 1000)
        transform_test = transforms.Compose([
            transforms.Resize((args.image_size, args.image_size), antialias=True),
            transforms.ToTensor(),
        ])
        test_set = datasets.ImageFolder(root=str(resolve_imagenet_root(getattr(args, 'data_root', '/data/imagenet'))),
                                        transform=transform_test)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, pin_memory=True,
                                                  num_workers=args.num_worker)
    else:
        raise NotImplemented

    return test_loader
