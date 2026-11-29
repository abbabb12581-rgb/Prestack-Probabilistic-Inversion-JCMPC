"""Evaluate one frozen clean-trained model at PW3. Never trains a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent

def plot_summary(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'axes.linewidth':1.,'pdf.fonttype':42})
    colors=['#c53730','#0868ac','#238b45']
    names=['Vp','Vs','RHOB'];symbols=[r'$V_p$',r'$V_s$',r'$\rho$']
    tags=['clean','20','15','10']
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for j,(name,symbol) in enumerate(zip(names,symbols)):
        for i,metric in enumerate(['r2','rmse']):
            values=[next(r for r in rows if r['parameter']==name and r['snr_db']==tag)[metric+'_mean'] for tag in tags]
            axes[i,j].plot(range(4),values,'o-',color=colors[j],lw=1.5,ms=4)
            axes[i,j].set_xticks(range(4),['Clean','20','15','10']);axes[i,j].set_xlabel('SNR (dB)')
            axes[i,j].set_ylabel(r'$R^2$' if metric=='r2' else ('RMSE (m/s)' if j<2 else r'RMSE (g/cm$^3$)'))
            axes[i,j].grid(False)
            if i==0:axes[i,j].set_title(symbol)
    fig.savefig(output/'noise_robustness.png',dpi=300,bbox_inches='tight')
    fig.savefig(output/'noise_robustness.pdf',dpi=300,bbox_inches='tight');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/noise.json')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true',help='One clean/noisy batch per case; NOT paper metrics.')
    a=p.parse_args();cfg=json.loads(a.config.read_text())
    if a.output.exists():p.error('Choose a new output directory; previous results are not overwritten.')
    from src.frozen import restore
    from src import model
    import torch
    frozen=restore(a.run_dir,a.data_dir,a.device,cfg['expected_epoch'])
    before=frozen.state_hash();ds=frozen.ds;win=ds.win
    class HeldOut(torch.utils.data.Dataset):
        def __len__(self):return min(2,len(frozen.taus)) if a.smoke else len(frozen.taus)
        def __getitem__(self,i):
            tau=int(frozen.taus[i]);x=torch.from_numpy(frozen.normalized_patch(cfg['heldout_line'],tau))
            y=torch.from_numpy(((ds.mod[cfg['heldout_line'],0,:,tau-win//2:tau+win//2+1].T-ds.Y_mean)/ds.Y_std).copy())
            return x,y,y,(cfg['heldout_line'],0,tau,True)
    loader=torch.utils.data.DataLoader(HeldOut(),batch_size=cfg['batch'],shuffle=False,collate_fn=model._collate)
    a.output.mkdir(parents=True)
    rows=[];original_denormalize=ds.denormalize_y
    for seed in cfg['seeds']:
        for snr in [None]+cfg['snr_db']:
            tag='clean' if snr is None else str(snr);out=a.output/f'seed_{seed}'/tag
            out.mkdir(parents=True)
            captured=[]
            def capture(value):
                physical=original_denormalize(value)
                captured.append(physical.detach().cpu().numpy().copy())
                return physical
            ds.denormalize_y=capture
            try:
                result=model.evaluate_fixed_model_noise_robustness(frozen.wrapper,loader,ds,frozen.device,str(out),
                    snr_levels=(snr,),n_weight_samples=cfg['mc'],seed=seed)
            finally:ds.denormalize_y=original_denormalize
            truth=np.concatenate(captured[::2]);prediction=np.concatenate(captured[1::2])
            np.savez_compressed(out/'curves.npz',truth=truth,prediction=prediction,sample_index=frozen.taus[:len(truth)])
            for row in result:rows.append(dict(row,seed=seed,snr_db=tag))
    assert before==frozen.state_hash(),'Evaluation changed model parameters'
    with (a.output/'noise_metrics_all.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for tag in ['clean']+[str(x) for x in cfg['snr_db']]:
        for parameter in ['Vp','Vs','RHOB']:
            group=[r for r in rows if r['snr_db']==tag and r['parameter']==parameter]
            row=dict(snr_db=tag,parameter=parameter,realizations=len(group))
            for metric in ['r2','mae','rmse']:
                values=[r[metric] for r in group]
                row[metric+'_mean']=float(np.mean(values));row[metric+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
            summary.append(row)
    with (a.output/'noise_metrics_summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    plot_summary(summary,a.output)
    report=dict(config=cfg,smoke_only=a.smoke,training_performed=False,model_state_unchanged=True,
        checkpoint_sha256=hashlib.sha256((a.run_dir/'output/best_bnn_with_physics.pt').read_bytes()).hexdigest(),
        protocol='Original patchwise Gaussian noise function; noisy lateral differences rebuilt before frozen normalization. Noise and Bayesian RNG seed both vary by realization. No SNR-specific fitting.',
        paper_noise_numbers_exact_reproduction_claim=False)
    (a.output/'noise_run_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
