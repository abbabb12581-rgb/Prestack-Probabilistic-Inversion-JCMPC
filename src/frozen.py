"""Restore the historical frozen model; no optimizer or training call."""
from pathlib import Path
from types import SimpleNamespace
import json, types, hashlib
import numpy as np
import torch
from . import model as src

def restore(run_dir, data_dir, device='cpu', expected_epoch=60):
    args=SimpleNamespace(run_dir=Path(run_dir),data_dir=Path(data_dir),expected_epoch=expected_epoch)
    if not src._HAS_BAYES:
        raise RuntimeError('bayesian-torch is required; deterministic fallback is not the published model.')
    device=torch.device(device)
    torch.set_num_threads(4)
    ckpt_path=args.run_dir/'output/best_bnn_with_physics.pt'
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    assert int(ckpt['epoch'])==args.expected_epoch, f"Expected epoch {args.expected_epoch}, got {ckpt['epoch']}"
    config=json.loads((args.run_dir/'effective_run_config.json').read_text())
    argv=config['effective_argv']
    def option(name,default,cast=float):return cast(argv[argv.index(name)+1]) if name in argv else default
    win=int(ckpt['win']);context=option('--line_ctx',11,int)
    components=option('--n_comp',3,int);nu=option('--student_df',6.)
    mean_x=np.asarray(ckpt['X_mean_supervised'],dtype=np.float32)
    std_x=np.asarray(ckpt['X_std_supervised'],dtype=np.float32)
    mean_y=np.asarray(ckpt['Y_mean'],dtype=np.float32)
    std_y=np.asarray(ckpt['Y_std'],dtype=np.float32)
    assert np.all(std_x>0) and np.all(std_y>0)
    channels=int(ckpt['inv_state']['encoder.conv1.weight'].shape[1])
    assert channels==7 and '--use_time_position' in argv
    src.COVARIANCE_MODE=str(ckpt['physics_config']['covariance_mode'])
    net=src.AttrNet25D(n_angles=3,win=win,line_ctx=context,in_ch=channels,
        feat_dim=int(ckpt['hidden']),hidden=int(ckpt['hidden']),bayes=True,n_comp=components).to(device)
    net.load_state_dict(ckpt['inv_state'],strict=True)
    physics_config=ckpt['physics']
    physics=src.AkiRichardsRickerPhysics(physics_config['angle_degrees'],
        dominant_freq=physics_config['dominant_freq_hz'],dt=physics_config['dt_seconds'],
        wavelet_len=physics_config['wavelet_len_samples'],smooth_sigma=physics_config['smooth_sigma_samples'],
        wavelet_phase_deg=physics_config['wavelet_phase_deg']).to(device)
    physics.load_state_dict(ckpt['physics_state'],strict=True)
    ym=torch.as_tensor(mean_y,device=device);ys=torch.as_tensor(std_y,device=device)
    wrapper=src.BNNVAIMPhysics(net,physics,denormalize_fn=lambda x:x*ys+ym,
        n_angles=3,win=win,x_mean=mean_x,x_std=std_x).to(device)
    wrapper.load_state_dict(ckpt['model_state'],strict=True)
    wrapper.student_df=nu;wrapper.eval();net.eval()
    assert not any(isinstance(m,(torch.nn.Dropout,torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)) for m in net.encoder.modules()), 'Encoder caching requires deterministic encoder'

    stack,key=src.load_4d(str(args.data_dir/'marmousi2_crop_stack4d_35hz.mat'))
    mod,_=src.load_4d(str(args.data_dir/'marmousi2_crop_mod4d.mat'))
    half=win//2;taus=np.arange(half,stack.shape[-1]-half,dtype=int)
    lines=np.arange(stack.shape[0]);N=len(taus);total=len(lines)*N
    ds=types.SimpleNamespace(stack=stack,mod=mod,L=stack.shape[0],T=stack.shape[1],A=3,N=stack.shape[-1],
        win=win,line_ctx=context,angles_idx=(0,1,2),props_idx=(0,1,2),add_line_diff=True,
        add_time_position=True,X_mean=mean_x,X_std=std_x,Y_mean=mean_y,Y_std=std_y,
        time_stride=1,denormalize_y=lambda y:y*torch.as_tensor(std_y,device=y.device)+torch.as_tensor(mean_y,device=y.device))
    ds._get_x_patch_25d=types.MethodType(src.VolumeWindowDataset._get_x_patch_25d,ds)
    def normalized_patch(l,tau):
        x=ds._get_x_patch_25d(int(l),0,int(tau))
        if mean_x.ndim==1:x=(x-mean_x[:,None,None])/std_x[:,None,None]
        else:x=(x-mean_x[:,None,:])/std_x[:,None,:]
        return x.astype(np.float32)

    def tensor_hash(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    return SimpleNamespace(wrapper=wrapper, net=net, ds=ds, checkpoint=ckpt,
        normalized_patch=normalized_patch, taus=taus, half=half, device=device,
        state_hash=lambda: tensor_hash(wrapper.state_dict()))
