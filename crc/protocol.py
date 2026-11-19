"""Fixed experimental protocol of the paper: attribute groups, rates, identity splits and control sets.

Everything here is data, not code paths; changing it changes the experiment.
"""

# ------------------------------------------------------------------ HRAvatar (relightable, re-expressible head avatars)
HRAVATAR = dict(
    groups=['xyz', 'rotation', 'scaling', 'opacity', 'albedo', 'roughness', 'reflectance'],
    channels={'xyz': 3, 'rotation': 4, 'scaling': 3, 'opacity': 1, 'albedo': 3, 'roughness': 1, 'reflectance': 1},
    development=['justin', 'nf_02', 'person_0004'],
    evaluation=['biden', 'marcel', 'nf_01', 'nf_03', 'obama', 'person_0000', 'yufeng'],
    reference_bits=11,                       # amplitude of calibration perturbations = e_g at uniform 11 bits
    seeds=[3101, 3102, 3103],
    signals={'S': 'captured', 'R': 'relight_delta', 'Rx': 'expression_delta'},
    # rates: name -> (bits per Gaussian, baseline name, baseline uniform depth or None for the heuristic)
    rates={'t144': (144, 'U', 9), 't152': (152, 'H', None), 't176': (176, 'U', 11), 't208': (208, 'U', 13)},
    dynamic_bits=10,                         # dynamic attributes: uniform 10 bits (8 / 12 at the FC-GS low / high levels)
    calibration={'frames': [11, 45], 'lights': ['goegap_road']},
    evaluation_controls={'frames': [29, 67, 113, 161, 211], 'lights': ['quadrangle_cloudy', 'story_studio_01'],
                         'yaw_degrees': [-10, -5, 0, 5, 10]},
    headroom={'identities': ['biden', 'marcel', 'nf_01'], 'max_steps': 3, 'max_delta': 4,
              'search_controls': {'frames': [29, 67, 113, 161, 211], 'lights': ['quadrangle_cloudy', 'story_studio_01'],
                                  'yaw_degrees': [0]}},
)

# ------------------------------------------------------------------ GaussianAvatars (expression-driven head avatars)
GAUSSIANAVATARS = dict(
    groups=['xyz', 'features_dc', 'features_rest', 'opacity', 'scaling', 'rotation'],
    channels={'xyz': 3, 'features_dc': 3, 'features_rest': 45, 'opacity': 1, 'scaling': 3, 'rotation': 4},
    development=['biden', 'justin', 'marcel'],
    evaluation=['nf_01', 'nf_02', 'nf_03', 'obama', 'person_0000', 'person_0004', 'yufeng'],
    reference_bits=10,
    seeds=[3001, 3002, 3003],
    signals={'S': 'image', 'R': 'expression_delta'},
    rates={'b8': (472, 'U', 8), 'bH': (496, 'H', None), 'b10': (590, 'U', 10), 'b12': (708, 'U', 12)},
    calibration={'anchor': 21, 'frames': [41, 61, 81]},
    evaluation_controls={'anchor': 1, 'frames': [13, 33, 73, 113], 'yaw_degrees': [-1, -0.5, 0, 0.5, 1]},
)

# ------------------------------------------------------------------ Relightable 3D Gaussians (static relightable scenes)
R3DG = dict(
    groups=['xyz', 'normal', 'scaling', 'rotation', 'opacity', 'base_color', 'roughness', 'incidents_dc', 'incidents_rest'],
    channels={'xyz': 3, 'normal': 3, 'scaling': 3, 'rotation': 4, 'opacity': 1, 'base_color': 3, 'roughness': 1,
              'incidents_dc': 3, 'incidents_rest': 45},
    # variant reported in Fig. 6: the two indirect-light tensors coded as one 48-channel group
    merged_groups=['xyz', 'normal', 'scaling', 'rotation', 'opacity', 'base_color', 'roughness', 'incidents'],
    merged_channels={'xyz': 3, 'normal': 3, 'scaling': 3, 'rotation': 4, 'opacity': 1, 'base_color': 3, 'roughness': 1, 'incidents': 48},
    scenes={'hotdog': 'Synthetic4Relight', 'air_baloons': 'Synthetic4Relight', 'chair': 'Synthetic4Relight', 'jugs': 'Synthetic4Relight',
            'lego': 'NeRF-Synthetic', 'ficus': 'NeRF-Synthetic', 'ship': 'NeRF-Synthetic', 'drums': 'NeRF-Synthetic'},
    reference_bits=10,
    seeds=[3101, 3102, 3103],
    signals={'S': 'image_original', 'R': 'relight_delta'},
    rates={'b8': (528, 'U', 8), 'bH': (552, 'H', None), 'b10': (660, 'U', 10), 'b12': (792, 'U', 12)},
    sample_num=384,
    calibration=dict(split='train', views=[0, 25, 50, 75], lights={'cal_env3': 'env_map/envmap3.exr', 'cal_comp': 'env_map/composition.hdr'}),
    evaluation_controls=dict(split='test', views=list(range(0, 200, 20)),
                             lights={'env6': 'env_map/envmap6.exr', 'env12': 'env_map/envmap12.exr', 'teaser': 'env_map/teaser.hdr'}),
    retrace={'scenes': ['hotdog', 'air_baloons', 'chair'], 'rate': 'b10', 'repeats': 3},
)

ASSETS = {'hravatar': HRAVATAR, 'gaussianavatars': GAUSSIANAVATARS, 'r3dg': R3DG}
