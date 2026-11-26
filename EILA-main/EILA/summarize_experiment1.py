"""Standard-library summaries; run python summarize_experiment1.py OUTPUT_DIRECTORY."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import sys


def summarize(directory):
    directory=Path(directory)
    specs={'gradient_cos':(['mode','step','model_a','model_b'],['cosine']),
           'features':(['mode','step','model'],['projection','feature_norm','feature_cos','guide_norm']),
           'updates':(['mode','step','model'],['E','delta_q','predicted_delta_q','step_l2','step_linf'])}
    for name,(keys,values) in specs.items():
        groups=defaultdict(list)
        with (directory/(name+'.csv')).open() as f:
            for row in csv.DictReader(f): groups[tuple(row[k] for k in keys)].append(row)
        with (directory/(name+'_summary.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys+['n']+[v+s for v in values for s in ['_mean','_valid_n']])
            writer.writeheader()
            for key,rows in groups.items():
                result=dict(zip(keys,key));result['n']=len(rows)
                for v in values:
                    numbers=[float(r[v]) for r in rows if math.isfinite(float(r[v]))]
                    result[v+'_mean']=sum(numbers)/len(numbers) if numbers else float('nan')
                    result[v+'_valid_n']=len(numbers)
                writer.writerow(result)
    groups=defaultdict(list)
    with (directory/'evaluation.csv').open() as f:
        for row in csv.DictReader(f):groups[(row['mode'],row['step'],row['model'],row['role'])].append(row)
    with (directory/'evaluation_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mode','step','model','role','n','clean_correct_n','ce_mean','margin_mean','misclassification_rate','asr_on_clean_correct'])
        writer.writeheader()
        for (mode,step,model,role),rows in groups.items():
            clean=sum(r['clean_correct']=='True' for r in rows)
            success=sum(r['attack_success']=='True' for r in rows)
            writer.writerow(dict(mode=mode,step=step,model=model,role=role,n=len(rows),clean_correct_n=clean,
                ce_mean=sum(float(r['ce']) for r in rows)/len(rows),margin_mean=sum(float(r['margin']) for r in rows)/len(rows),
                misclassification_rate=sum(r['adv_correct']=='False' for r in rows)/len(rows),
                asr_on_clean_correct=success/clean if clean else float('nan')))
    # Count true simultaneous progress per image/update, not separate model averages.
    by_image=defaultdict(list)
    with (directory/'updates.csv').open() as f:
        for row in csv.DictReader(f):by_image[(row['mode'],row['step'],row['image_id'])].append(row)
    groups=defaultdict(list)
    for (mode,step,_),rows in by_image.items():groups[(mode,step)].append(rows)
    with (directory/'joint_progress_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mode','step','n','all_delta_q_positive_rate','all_E_positive_rate','zero_step_rate'])
        writer.writeheader()
        for (mode,step),images in groups.items():
            writer.writerow(dict(mode=mode,step=step,n=len(images),
                all_delta_q_positive_rate=sum(all(float(r['delta_q'])>0 for r in rs) for rs in images)/len(images),
                all_E_positive_rate=sum(all(float(r['E'])>0 for r in rs) for rs in images)/len(images),
                zero_step_rate=sum(all(r['zero_step']=='True' for r in rs) for rs in images)/len(images)))

if __name__=='__main__':summarize(sys.argv[1])
