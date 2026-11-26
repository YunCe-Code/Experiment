import csv
import sys
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'EILA'))
from utils.experiment1 import PairedExperiment, CSVLogs, cosine
from summarize_experiment1 import summarize

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

class Toy(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.features=nn.Linear(4,5)
            self.head=nn.Linear(5,3)
    def forward(self,x):return self.head(torch.tanh(self.features(x.flatten(1))))

class Tests(unittest.TestCase):
    def run_trial(self,x,ids,start,root,*,iters1=2):
        models={'cnn':Toy(1),'vit':Toy(2)}
        target=Toy(3).eval()
        engine=PairedExperiment(models,dict.fromkeys(models,'features'),eps=.12,alpha=.04,iters1=iters1,iters2=3)
        logs=CSVLogs(root)
        try:
            result=engine.run(x,torch.zeros(len(x),dtype=torch.long),ids,start,logs,targets={'heldout':target},checkpoints=[1])
        finally:engine.close();logs.close()
        self.assertTrue(all(len(m.features._forward_hooks)==0 for m in models.values()))
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        return result

    def test_paired_batch_invariance_and_logs(self):
        x=torch.tensor([[[[.01,.4],[.8,.99]]],[[[.3,.6],[.2,.7]]]])
        start=(x+.001).clamp(0,1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); batch=self.run_trial(x,[7,8],start,root/'batch')
            for k in range(2):
                single=self.run_trial(x[k:k+1],[7+k],start[k:k+1],root/str(k))
                for mode in batch:
                    self.assertTrue(torch.allclose(batch[mode][k:k+1],single[mode],atol=1e-6))
                    self.assertLessEqual((batch[mode]-x).abs().max().item(),.120001)
                    self.assertTrue(((batch[mode]>=0)&(batch[mode]<=1)).all())
            rows=read_rows(root/'batch'/'updates.csv')
            self.assertEqual(len(rows),2*2*3*2)
            for r in rows:self.assertLessEqual(abs(float(r['E'])),1.00001)
            features=read_rows(root/'batch'/'features.csv')
            for mode in batch:
                for image in [7,8]:
                    for model in ['cnn','vit']:
                        increments=sum(float(r['delta_q']) for r in rows if r['mode']==mode and int(r['image_id'])==image and r['model']==model)
                        end=[r for r in features if r['mode']==mode and int(r['image_id'])==image and r['model']==model and r['step']=='3'][0]
                        self.assertAlmostEqual(increments,float(end['projection']),places=6)
            summarize(root/'batch')
            evaluations=read_rows(root/'batch'/'evaluation.csv')
            self.assertEqual(set(r['step'] for r in evaluations),{'0','1','3'})
            self.assertTrue((root/'batch'/'joint_progress_summary.csv').exists())

    def test_shared_guidance_matches_uniform_logits_reference(self):
        import torch.nn.functional as F
        models={'cnn':Toy(1),'vit':Toy(2)}
        engine=PairedExperiment(models,dict.fromkeys(models,'features'),eps=.12,alpha=.04,iters1=3,iters2=1)
        x=torch.tensor([[[[.2,.4],[.6,.8]]]])
        y=torch.tensor([1]); start=x+.001
        try:
            actual=engine.guidance(x,y,start,'shared')['cnn']
            reference=start.clone()
            for _ in range(3):
                reference=reference.detach().requires_grad_(True)
                logits=torch.stack([model(reference) for model in models.values()]).mean(0)
                loss=F.cross_entropy(logits,y)
                grad=torch.autograd.grad(loss,reference)[0]
                reference=(x+(reference.detach()+.04*grad.sign()-x).clamp(-.12,.12)).clamp(0,1)
            self.assertTrue(torch.equal(actual,reference))
        finally: engine.close()

    def test_observation_does_not_change_attack(self):
        from utils.eila import EILA
        x=torch.tensor([[[[.2,.4],[.6,.8]]]])
        y=torch.zeros(1,dtype=torch.long);start=x+.001
        with tempfile.TemporaryDirectory() as tmp:
            observed=self.run_trial(x,[0],start,tmp)
            for mode in ('shared','independent'):
                models={'cnn':Toy(1),'vit':Toy(2)}
                with EILA(models,layers=dict.fromkeys(models,'features'),eps=.12,alpha=.04,iters1=2,iters2=3,
                          guidance_ensemble='uniform_logits',use_pcgrad=False) as attack:
                    plain=attack(x,y,guidance_mode=mode,initial_adv=start)
                self.assertTrue(torch.equal(plain,observed[mode]))

    def test_imagenet_root_resolution(self):
        from utils.data_paths import resolve_imagenet_root
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(resolve_imagenet_root(root),root)
            (root/'train').mkdir()
            with self.assertRaises(ValueError):resolve_imagenet_root(root)
            (root/'val').mkdir()
            self.assertEqual(resolve_imagenet_root(root),root/'val')
            self.assertEqual(resolve_imagenet_root(root/'val'),root/'val')

    def test_zero_guide_is_explicit(self):
        x=torch.full((1,1,2,2),.5)
        with tempfile.TemporaryDirectory() as tmp:
            result=self.run_trial(x,[0],x.clone(),tmp,iters1=0)
            for image in result.values():self.assertTrue(torch.equal(x,image))
            rows=read_rows(Path(tmp)/'updates.csv')
            self.assertTrue(all(r['zero_gradient']=='True' and r['E']=='nan' for r in rows))

    def test_cosine_known_and_zero(self):
        a=torch.tensor([[1.,0.],[0.,0.]])
        b=torch.tensor([[-1.,0.],[1.,0.]])
        result=cosine(a,b)
        self.assertEqual(result[0].item(),-1)
        self.assertTrue(torch.isnan(result[1]))

if __name__=='__main__':unittest.main()
