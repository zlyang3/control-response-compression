"""Render an HRAvatar model under a control set (run as a separate process inside the HRAvatar checkout).

    python -m crc.assets.hravatar.render_controls --hravatar <HRAvatar checkout> --envmaps <prefiltered envmap folder>
        --model-path <model folder> --output <out folder> --control-spec <json> --opacity-override <npy>

Control spec: {"frames": [...], "lights": [...], "yaw_degrees": [...], "light_dirs": {name: folder} (optional)}.
For every yaw, writes float renders <out>/yaw_<deg>/expression_fixed_light/NNN.npy (expression of frame i, captured
light, all other FLAME parameters and the camera fixed to the first frame) and <out>/yaw_<deg>/light_<name>/NNN.npy
(the same frames relit to each environment light). Yaw is a world-y orbit of the reference camera.
The opacity override lets the caller pass decoded opacity values exactly as stored.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np


def patch_chumpy_numpy_aliases() -> None:
    for name, value in {'bool': bool, 'int': int, 'float': float, 'complex': complex, 'object': object, 'unicode': str, 'str': str}.items():
        if not hasattr(np, name):
            setattr(np, name, value)


def add_render_args(parser):
    from arguments import PipelineParams, add_more_argument
    pipeline = PipelineParams(parser)
    parser.add_argument('--epoch', default=-1, type=int)
    parser.add_argument('--quiet', action='store_true')
    for flag in ['skip_train', 'skip_test', 'render_multi_views', 'render_albedo', 'render_irradiance', 'render_specular', 'render_normal',
                 'render_KS', 'render_roughness', 'render_reflectance', 'render_depth', 'render_depth_normal', 'render_envmap',
                 'render_relighting', 'render_material_editing', 'with_relight_background']:
        parser.add_argument('--' + flag, action='store_true', default=False)
    for name in ['corss_source_paths', 'param_net_ckpt_paths', 'envmap_path']:
        parser.add_argument('--' + name, nargs='+', type=str, default=[])
    parser.add_argument('--envmap_id', nargs='+', type=int, default=[0])
    for name in ['test_static_multiviews_idxs', 'train_static_multiviews_idxs', 'test_static_relight_idxs', 'train_static_relight_idxs',
                 'test_static_material_edting_idxs', 'train_static_material_edting_idxs']:
        parser.add_argument('--' + name, nargs='+', type=int, default=[])
    parser.add_argument('--source_params_path', type=str, default='')
    add_more_argument(parser)
    return pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hravatar', required=True, type=Path)
    p.add_argument('--envmaps', required=True, type=Path)
    p.add_argument('--model-path', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--control-spec', required=True, type=Path)
    p.add_argument('--opacity-override', required=True, type=Path)
    p.add_argument('--epoch', type=int, default=15)
    p.add_argument('--source-path', default=None, help='prepared INSTA sequence; overrides the path stored in the model config')
    a = p.parse_args()
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    patch_chumpy_numpy_aliases()
    root = a.hravatar.resolve()
    sys.path[:0] = [str(root / 'submodules/simple-knn'), str(root)]
    os.chdir(root)
    import torch
    from arguments import ModelParams, get_combined_args
    from scene import GaussianHeadModel, Head_Scene
    from scene.data_loader import TrackedData
    from gaussian_renderer import render_with_deferred
    from net_modules.NVDIFFREC.envmap import EnvironmentMap_relight
    parser = argparse.ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = add_render_args(parser)
    sys.argv = ['render_controls', '--model_path', a.model_path, '--epoch', str(a.epoch), '--quiet']
    args = get_combined_args(parser, model)
    args.with_param_net_smirk = False; args.with_intrinsic_supervise = False; args.device = 'cuda:0'
    if a.source_path:
        args.source_path = a.source_path
    data = TrackedData(args.source_path, args, split='test', pre_load=False)
    spec = json.loads(a.control_spec.read_text())
    frames = [data[i] for i in spec['frames']]
    gaussians = GaussianHeadModel(args.sh_degree, args)
    Head_Scene(args, gaussians, load_epoch=a.epoch, dataset=data)
    gaussians.set_eval(True)
    override = torch.as_tensor(np.load(a.opacity_override), device=gaussians._opacity.device, dtype=gaussians._opacity.dtype)
    assert override.shape == gaussians._opacity.shape
    with torch.no_grad():
        gaussians._opacity.copy_(override)
    pipe = pipeline.extract(args)
    bg = torch.zeros(3, device='cuda')
    anchor = frames[0]
    yaws = spec.get('yaw_degrees', [0])

    def orbit(camera, degrees):
        cam = copy.deepcopy(camera)
        if degrees == 0:
            return cam
        t = np.deg2rad(degrees)
        rot = torch.tensor([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]],
                           dtype=cam.world_view_transform.dtype, device=cam.world_view_transform.device)
        c2w = cam.world_view_transform.T.inverse(); c2w[:3, :3] = rot @ c2w[:3, :3]; c2w[:3, 3] = rot @ c2w[:3, 3]
        w2c = c2w.inverse()
        cam.world_view_transform = w2c.T.contiguous(); cam.full_proj_transform = cam.world_view_transform @ cam.projection_matrix
        cam.camera_center = cam.world_view_transform.inverse()[3, :3]
        cam.R = w2c[:3, :3].T.contiguous(); cam.T = w2c[:3, 3].contiguous(); cam.extrinsic_matrix = w2c.contiguous().cuda()
        return cam

    def save(cam, folder, i, light=None):
        for yaw in yaws:
            target = out / f'yaw_{yaw}' / folder; target.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                rgb = render_with_deferred(orbit(cam, yaw), gaussians, pipe, bg, other_envmap=light)['render']
            if not torch.isfinite(rgb).all():
                raise ValueError('non-finite render')
            np.save(target / f'{i:03d}.npy', rgb.detach().cpu().numpy().astype(np.float32))

    cams = []
    for i, driver in enumerate(frames):   # expression and jaw from frame i; camera, shape, translation, global/neck/eye pose from the anchor
        cam = copy.deepcopy(anchor)
        cam.exp_code = driver.exp_code.clone()
        cam.full_pose_code = anchor.full_pose_code.clone(); cam.full_pose_code[:, 6:9] = driver.full_pose_code[:, 6:9]
        if getattr(driver, 'eyelid_code', None) is not None:
            cam.eyelid_code = driver.eyelid_code.clone()
        save(cam, 'expression_fixed_light', i); cams.append(cam)
    for name in spec['lights']:
        light = EnvironmentMap_relight(str(Path(spec.get('light_dirs', {}).get(name, a.envmaps / name))))
        light.set_rotate_y(0)
        for i, cam in enumerate(cams):
            save(cam, 'light_' + name, i, light)
    (out / 'controls.json').write_text(json.dumps({'frames': spec['frames'], 'lights': spec['lights'], 'yaw_degrees': yaws}, indent=2) + '\n')
    print('RENDER_COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
