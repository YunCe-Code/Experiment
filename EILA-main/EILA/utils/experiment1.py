"""Paired shared/independent experiment; no adaptive weights or PCGrad."""
import csv
from pathlib import Path
import torch
import torch.nn.functional as F
from utils.eila import EILA


def flat(x):
    return x.flatten(1)


def cosine(a, b):
    a, b = flat(a), flat(b)
    den = a.norm(dim=1) * b.norm(dim=1)
    return torch.where(den > 0, (a*b).sum(1)/den.clamp_min(1e-30), torch.full_like(den, float('nan')))


def scalar(x):
    return x.detach().cpu().tolist()


class CSVLogs:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files, self.writers = {}, {}

    def write(self, name, rows):
        if not rows:
            return
        if name not in self.writers:
            f = (self.directory / (name + '.csv')).open('w', newline='', encoding='utf-8')
            self.files[name] = f
            self.writers[name] = csv.DictWriter(f, fieldnames=list(rows[0]))
            self.writers[name].writeheader()
        self.writers[name].writerows(rows)
        self.files[name].flush()

    def close(self):
        for f in self.files.values():
            f.close()


class ExperimentObserver:
    def __init__(self, engine, mode, y, ids, logs, targets, checkpoints, clean_predictions):
        self.engine,self.mode,self.y,self.ids,self.logs = engine,mode,y,ids,logs
        self.targets,self.checkpoints,self.clean_predictions = targets,checkpoints,clean_predictions

    def on_guidance(self, images):
        for source in (['shared'] if self.mode == 'shared' else self.engine.names):
            image = images[self.engine.names[0] if source == 'shared' else source]
            for name in self.engine.names:
                logits, _ = self.engine._forward(name,image)
                self._eval_rows(self.logs,'guidance',self.mode,-1,name,'surrogate',logits,self.y,self.ids,self.clean_predictions[name],guide_source=source)

    def on_model_state(self,t,name,q,change,logits,guide,guide_norm):
        self.logs.write('features',[dict(image_id=i,mode=self.mode,step=t,model=name,projection=p,
            feature_norm=n,feature_cos=c,guide_norm=g) for i,p,n,c,g in zip(self.ids,scalar(q),
            scalar(change.norm(dim=1)),scalar(cosine(change,guide)),scalar(guide_norm))])
        if t in self.checkpoints:
            self._eval_rows(self.logs,'evaluation',self.mode,t,name,'surrogate',logits,self.y,self.ids,self.clean_predictions[name])

    def on_state(self,t,current):
        if t in self.checkpoints:
            for name,model in self.targets.items():
                self._eval_rows(self.logs,'evaluation',self.mode,t,name,'target',model(current),self.y,self.ids,self.clean_predictions[name])

    def on_step(self,t,gradients,displacement,before,after):
        for name, g in gradients.items():
            l1 = flat(g).abs().sum(1)
            dot = flat(g*displacement).sum(1)
            efficiency = torch.where(l1 > 0, dot/(self.engine.alpha*l1).clamp_min(1e-30), torch.full_like(l1, float('nan')))
            pred = dot
            delta_q = after[name]-before[name]
            values = dict(E=scalar(efficiency), predicted_delta_q=scalar(pred), delta_q=scalar(delta_q),
                grad_l2=scalar(flat(g).norm(dim=1)), grad_l1=scalar(l1),
                step_l2=scalar(flat(displacement).norm(dim=1)),
                step_linf=scalar(flat(displacement).abs().max(1).values),
                zero_gradient=scalar(l1 == 0), zero_step=scalar(flat(displacement).norm(dim=1) == 0))
            self.logs.write('updates', [dict(image_id=image_id, mode=self.mode, step=t, next_step=t+1, model=name,
                **{key:val[k] for key,val in values.items()}) for k,image_id in enumerate(self.ids)])
        for i, a in enumerate(self.engine.names):
            for b in self.engine.names[i+1:]:
                cs = cosine(gradients[a], gradients[b])
                self.logs.write('gradient_cos', [dict(image_id=k, mode=self.mode, step=t, model_a=a, model_b=b, cosine=c)
                                            for k,c in zip(self.ids,scalar(cs))])

    @staticmethod
    def _eval_rows(logs, table, mode, t, name, role, logits, y, ids, clean_pred, **extra):
        with torch.no_grad():
            true = logits.gather(1, y[:,None]).squeeze(1)
            other = logits.clone().scatter(1, y[:,None], float('-inf')).max(1).values
            ce = F.cross_entropy(logits, y, reduction='none')
            pred = logits.argmax(1)
            rows = [dict(image_id=i, mode=mode, step=t, model=name, role=role, ce=c, margin=m,
                         clean_correct=bool(cc), adv_correct=bool(ac), attack_success=bool(cc and not ac), **extra)
                    for i,c,m,cc,ac in zip(ids,scalar(ce),scalar(other-true),scalar(clean_pred==y),scalar(pred==y))]
            logs.write(table, rows)


class PairedExperiment:
    """Orchestration only: model evaluation/CSV live in Observer, attacks in EILA."""
    def __init__(self,models,layers,**kwargs):
        self.models,self.names = models,list(models)
        if len(models)<2: raise ValueError('Paired experiment needs at least two surrogates.')
        self.attack = EILA(models,layers=layers,guidance_ensemble='uniform_logits',use_pcgrad=False,**kwargs)

    def close(self): self.attack.close()

    def guidance(self,*args,**kwargs): return self.attack.guidance(*args,**kwargs)

    def run(self,x,y,ids,start,logs,*,targets=None,checkpoints=(),save_dir=None):
        targets=targets or {}
        if set(targets)&set(self.models): raise ValueError('Targets must be held out.')
        checkpoints=set(checkpoints)|{0,self.attack.iters2}
        with torch.no_grad():
            clean_predictions={n:m(x).argmax(1) for n,m in {**self.models,**targets}.items()}
        results={}
        for mode in ('shared','independent'):
            observer=ExperimentObserver(self.attack,mode,y,ids,logs,targets,checkpoints,clean_predictions)
            results[mode]=self.attack(x,y,guidance_mode=mode,initial_adv=start,observer=observer)
            if save_dir:
                Path(save_dir).mkdir(parents=True,exist_ok=True)
                torch.save(dict(ids=ids,labels=y.cpu(),clean=x.cpu(),final=results[mode].cpu()),Path(save_dir)/f'{ids[0]}_{mode}.pt')
        return results
