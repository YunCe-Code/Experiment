"""Run: python experiment1.py --output ./exp1"""
import argparse
import csv
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
import yaml
from utils.experiment1 import PairedExperiment, CSVLogs
from utils.data_paths import resolve_imagenet_root
from summarize_experiment1 import summarize

LAYERS = {'resnet18':'layer3.0','resnet50':'layer3.0','inc_v3':'Mixed_6a',
          'swin_t':'layers.2.blocks.1','vit_t':'blocks.6','deit_t':'blocks.6'}

class IndexedFolder(datasets.ImageFolder):
    def __init__(self, root, transform, label_map=None):
        super().__init__(root, transform=transform)
        self.label_map = label_map
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        relative = Path(self.samples[index][0]).relative_to(self.root).as_posix()
        if self.label_map is not None:
            key = relative if relative in self.label_map else relative.split('/')[0]
            label = int(self.label_map[key])
        return image, label, index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='/data/imagenet', help='ImageNet root containing val/, or validation ImageFolder itself.')
    p.add_argument('--output', default='./experiment1_results')
    p.add_argument('--surrogates', nargs='+', default=['resnet18','vit_t'])
    p.add_argument('--targets', nargs='*', default=['resnet50','deit_t'])
    p.add_argument('--layers', nargs='+', help='One network-relative layer path per surrogate.')
    p.add_argument('--samples', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--eps', type=float, default=8/255)
    p.add_argument('--alpha', type=float, default=1/255)
    p.add_argument('--iters1', type=int, default=10)
    p.add_argument('--iters2', type=int, default=50)
    p.add_argument('--checkpoints', type=int, nargs='*', default=[0,5,10,20,30,40,50])
    p.add_argument('--grad-norm', choices=['mean_abs','l2'], default='mean_abs')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save-final', action='store_true')
    p.add_argument('--label-map', help='JSON: relative image path or folder -> ImageNet class index (0..999).')
    p.add_argument('--local-checkpoints', help='JSON: model alias -> checkpoint path (raw state_dict or state_dict/model wrapper).')
    p.add_argument('--preprocessing', choices=['legacy','pretrained'], default='legacy',
                   help='legacy reproduces uploaded wrappers; pretrained uses checkpoint mean/std. Both retain square resize.')
    args = p.parse_args()
    if len(set(args.surrogates)) != len(args.surrogates) or len(set(args.targets)) != len(args.targets):
        p.error('Model aliases must be unique.')
    if set(args.surrogates) & set(args.targets):
        p.error('Targets cannot also be surrogates.')
    if args.samples <= 0 or args.batch_size <= 0 or args.iters2 < 1:
        p.error('samples, batch-size and iters2 must be positive.')
    layers = args.layers or [LAYERS[n] for n in args.surrogates]
    if len(layers) != len(args.surrogates):
        p.error('Supply exactly one layer per surrogate.')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        p.error('Output directory must be empty; choose a new path to avoid mixing runs.')
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    root = Path(__file__).parent
    specs = {}
    for filename in ['checkpoint.yaml','test.yaml']:
        specs.update(yaml.safe_load((root/'configs'/filename).read_text()))
    local = json.loads(Path(args.local_checkpoints).read_text()) if args.local_checkpoints else {}
    models, preprocessing = {}, {}
    for name in args.surrogates + args.targets:
        net = timm.create_model(specs[name]['full_name'], pretrained=name not in local, num_classes=1000)
        if name in local:
            state = torch.load(local[name], map_location='cpu', weights_only=True)
            state = state.get('state_dict', state.get('model', state))
            state = {k.removeprefix('module.'):v for k,v in state.items()}
            net.load_state_dict(state, strict=True)
        if args.preprocessing == 'legacy':
            half = any(token in name for token in ['inc','vit','bit','mixer'])
            mean, std = ((.5,)*3,(.5,)*3) if half else ((.485,.456,.406),(.229,.224,.225))
        else:
            mean, std = net.pretrained_cfg['mean'], net.pretrained_cfg['std']
        preprocessing[name] = dict(mean=mean, std=std, timm_name=specs[name]['full_name'],
                                   local_checkpoint=local.get(name))
        models[name] = nn.Sequential(transforms.Normalize(mean,std),net).to(device).eval()
        for param in models[name].parameters(): param.requires_grad_(False)
    labels = json.loads(Path(args.label_map).read_text()) if args.label_map else None
    resolved_root = resolve_imagenet_root(args.data_root)
    print(f'Validation directory: {resolved_root}', flush=True)
    data = IndexedFolder(str(resolved_root), transforms.Compose([
        transforms.Resize((args.image_size,args.image_size), antialias=True),transforms.ToTensor()]),labels)
    if labels is None and len(data.classes) != 1000:
        raise ValueError('ImageFolder has fewer/more than 1000 classes. Supply --label-map; subset folder indices are not ImageNet labels.')
    indices = random.Random(args.seed).sample(range(len(data)),min(args.samples,len(data)))
    manifest = [dict(image_id=i, path=Path(data.samples[i][0]).relative_to(data.root).as_posix()) for i in indices]
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (out/'config.json').write_text(json.dumps(dict(args=vars(args), layers=layers, preprocessing=preprocessing,
        resolved_data_root=str(resolved_root),torch_version=torch.__version__,timm_version=timm.__version__,guidance='uniform_logits_ce',pcgrad=False,
        stage2_init='clean',initialization='per-image seeded noise shared across both modes'),indent=2),encoding='utf-8')
    loader = DataLoader(Subset(data,indices), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    engine = PairedExperiment({n:models[n] for n in args.surrogates},dict(zip(args.surrogates,layers)),
        eps=args.eps,alpha=args.alpha,iters1=args.iters1,iters2=args.iters2,grad_norm=args.grad_norm)
    logs = CSVLogs(out)
    try:
        for batch, (x,y,ids) in enumerate(loader):
            ids=ids.tolist(); x,y=x.to(device),y.to(device)
            noises=[]
            for i in ids:
                gen=torch.Generator(device='cpu').manual_seed(args.seed+i)
                noises.append(torch.randn(x.shape[1:],generator=gen))
            start=(x+.001*torch.stack(noises).to(device)).clamp(0,1)
            start=(x+(start-x).clamp(-args.eps,args.eps)).clamp(0,1)
            engine.run(x,y,ids,start,logs,targets={n:models[n] for n in args.targets},
                       checkpoints=args.checkpoints,save_dir=out/'final' if args.save_final else None)
            print(f'Batch {batch+1}: {len(ids)} paired images complete',flush=True)
    finally:
        engine.close();logs.close()
    summarize(out)

if __name__ == '__main__': main()
