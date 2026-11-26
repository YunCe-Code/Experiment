"""Single attack implementation; experiment observers never select update directions.

Defaults preserve legacy six-model weighting/PCGrad. Experiment 1 explicitly uses
uniform_logits and use_pcgrad=False. Projection gradients use per-image sums;
positive batch/model scaling cancels under normalization and sign.
"""
import torch
import torch.nn.functional as F


def flat(x):
    return x.flatten(1)


class EILA:
    DEFAULT_NAMES = ['resnet18','resnet50','inc_v3','swin_t','vit_t','deit_t']
    DEFAULT_LAYERS = ['layer3.0','layer3.0','Mixed_6a','layers.2.blocks.1','blocks.6','blocks.6']

    def __init__(self, models, eps=8/255, alpha=1/255, max_value=1., min_value=0.,
                 iters1=10, iters2=50, device=None, *, model_names=None, layers=None,
                 grad_norm='mean_abs', guidance_ensemble='legacy_weighted', use_pcgrad=True):
        if not isinstance(models, dict):
            if model_names is None:
                if len(models) != 6:
                    raise ValueError('Specify model_names and layers for a non-legacy model list.')
                model_names = self.DEFAULT_NAMES
            if len(model_names) != len(models) or len(set(model_names)) != len(models):
                raise ValueError('Unique model_names must match models.')
            models = dict(zip(model_names, models))
        if layers is None:
            lookup = dict(zip(self.DEFAULT_NAMES, self.DEFAULT_LAYERS))
            layers = {name:lookup[name] for name in models}
        self._initialize(models, layers, eps=eps, alpha=alpha, iters1=iters1, iters2=iters2,
                         grad_norm=grad_norm, guidance_ensemble=guidance_ensemble,
                         use_pcgrad=use_pcgrad, device=device, min_value=min_value, max_value=max_value)

    def _initialize(self, models, layers, *, eps=8/255, alpha=1/255,
                 iters1=10, iters2=50, grad_norm='mean_abs', guidance_ensemble='uniform_logits',
                 use_pcgrad=False, device=None, min_value=0., max_value=1.):
        if not models or set(models) != set(layers):
            raise ValueError('Supply >=1 surrogate and one layer path per surrogate.')
        if eps < 0 or alpha <= 0 or min(iters1, iters2) < 0:
            raise ValueError('Invalid attack parameters.')
        if grad_norm not in ('mean_abs', 'l2'):
            raise ValueError('Unknown gradient normalization.')
        self.models, self.names = models, list(models)
        self.eps, self.alpha = eps, alpha
        self.iters1, self.iters2, self.grad_norm = iters1, iters2, grad_norm
        self.guidance_ensemble, self.use_pcgrad = guidance_ensemble, use_pcgrad
        if guidance_ensemble not in ('uniform_logits', 'legacy_weighted'):
            raise ValueError('Unknown ensemble objective.')
        self.device = device
        self.min_value, self.max_value = min_value, max_value
        if min_value >= max_value:
            raise ValueError('Invalid pixel bounds.')
        self.features, self.handles = {}, []
        try:
            for name, model in models.items():
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                net = model[1] if isinstance(model, torch.nn.Sequential) else model
                self.handles.append(net.get_submodule(layers[name]).register_forward_hook(self._hook(name)))
        except Exception:
            self.close()
            raise

    def _hook(self, name):
        def capture(module, inputs, output):
            if not torch.is_tensor(output):
                raise TypeError('Selected layer must return a tensor.')
            self.features[name] = output
        return capture

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.features.clear()

    def step(self, clean, current, direction):
        return (clean + (current.detach() + self.alpha*direction.sign() - clean).clamp(-self.eps, self.eps)).clamp(self.min_value, self.max_value).detach()

    def _forward(self, name, x):
        logits = self.models[name](x)
        feature = self.features.pop(name)
        return logits, feature

    def guidance(self, x, y, start, mode):
        def generate(names):
            current = start.clone()
            for _ in range(self.iters1):
                current = current.detach().requires_grad_(True)
                outputs = []
                for name in names:
                    logits, _ = self._forward(name, current)
                    outputs.append(logits)
                # Original ensemble objective, with adaptive weights replaced by 1/N.
                if len(names) > 1 and self.guidance_ensemble == 'legacy_weighted':
                    losses = [F.cross_entropy(o, y) for o in outputs]
                    grads = [torch.autograd.grad(l, current, retain_graph=True)[0] for l in losses]
                    scores = torch.zeros(len(names), device=x.device)
                    with torch.no_grad():
                        for j, g in enumerate(grads):
                            probe = self.step(x, current, g)
                            for i, name in enumerate(names):
                                if i != j:
                                    logits, _ = self._forward(name, probe)
                                    scores[j] += F.cross_entropy(logits, y)
                    weights = scores.softmax(0)
                    logits = (torch.stack(outputs)*weights[:, None, None]).sum(0)
                else:
                    logits = torch.stack(outputs).mean(0)
                loss = F.cross_entropy(logits, y, reduction='sum')
                grad = torch.autograd.grad(loss, current)[0]
                current = self.step(x, current, grad)
            return current.detach()
        if mode == 'shared':
            guide = generate(self.names)
            return {name: guide for name in self.names}
        if mode == 'independent':
            return {name: generate([name]) for name in self.names}
        raise ValueError(mode)

    def _projection(self, name, x, clean_features, guides):
        logits, h = self._forward(name, x)
        change = flat(h) - clean_features[name]
        projection = (change*guides[name]).sum(1)
        return projection, change, logits

    def _pcgrad(self, grads):
        values = list(grads.values())
        projected = [g.clone() for g in values]
        for i in range(len(values)):
            for j in range(len(values)):
                if i == j:
                    continue
                dot = (projected[i]*values[j]).sum()
                den = values[j].square().sum()
                if dot < 0 and den > 0:
                    projected[i] -= dot/den*values[j]
        return dict(zip(grads, projected))

    def _normalize(self, g):
        norm = flat(g).norm(dim=1) if self.grad_norm == 'l2' else flat(g).abs().mean(1)
        return g/norm.clamp_min(1e-30).view(-1, *([1]*(g.ndim-1)))

    def attack(self, data, label, idx=-1, *, guidance_mode='shared', initial_adv=None, observer=None):
        if not self.handles:
            raise RuntimeError('Attack hooks have been closed.')
        x, y = data.detach().clone(), label.detach()
        if self.device is not None:
            x, y = x.to(self.device), y.to(self.device)
        if initial_adv is None:
            initial_adv = x + .001*torch.randn_like(x)
        start = (x+(initial_adv.detach().to(x)-x).clamp(-self.eps,self.eps)).clamp(self.min_value,self.max_value)
        with torch.enable_grad():
            with torch.no_grad():
                clean_features = {}
                for name in self.names:
                    _, h = self._forward(name,x)
                    clean_features[name] = flat(h).detach().clone()
            images = self.guidance(x,y,start,guidance_mode)
            guides, norms = {}, {}
            with torch.no_grad():
                for name in self.names:
                    _, h = self._forward(name,images[name])
                    d = flat(h)-clean_features[name]
                    norms[name] = d.norm(dim=1)
                    guides[name] = d/norms[name].clamp_min(1e-30)[:,None]
                if observer:
                    observer.on_guidance(images)
            current = x.clone()
            for t in range(self.iters2+1):
                current = current.detach().requires_grad_(t < self.iters2)
                gradients, before = {}, {}
                for name in self.names:
                    with torch.set_grad_enabled(t < self.iters2):
                        q, change, logits = self._projection(name,current,clean_features,guides)
                        if t < self.iters2:
                            gradients[name] = torch.autograd.grad(q.sum(),current)[0].detach()
                    before[name] = q.detach()
                    if observer:
                        observer.on_model_state(t,name,q.detach(),change.detach(),logits.detach(),guides[name],norms[name])
                if observer:
                    with torch.no_grad(): observer.on_state(t,current.detach())
                if t == self.iters2:
                    break
                used = self._pcgrad(gradients) if self.use_pcgrad else gradients
                direction = torch.stack([self._normalize(g) for g in used.values()]).mean(0)
                updated = self.step(x,current,direction)
                if observer:
                    with torch.no_grad():
                        after = {name:self._projection(name,updated,clean_features,guides)[0] for name in self.names}
                        observer.on_step(t,gradients,updated-current.detach(),before,after)
                current = updated
        self.features.clear()
        return current.detach()

    def __call__(self, data, label, idx=-1, **kwargs):
        return self.attack(data,label,idx,**kwargs)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
