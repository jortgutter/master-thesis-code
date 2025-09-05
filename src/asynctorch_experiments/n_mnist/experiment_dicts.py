EXPERIMENTS = {
    'default': {
        'build_params':{
            'simplified_torch': False,
            'input_shape': (2,10,10),
            'layer_shapes': [(64, ), (10, )],
            'n_outputs': 10,
            'timestep_size': 20000,
            'scheduler': 'random',
            'loss_fn': 'rate',
            'acc_fns': ['spike'],
            'F_train': '128',
            'Fs_test': ['128'],
            'max_post_output_steps': 0,
            # neuron parameters
            'neuron_model': 'lif',
            'threshold': 0.3,
            'tau_m': 1000,
            'keep_modulo': False,
            'quantize_weight_bits': 0,
            'quantize_membrane_bits': 0,
            'prioritize_input': True,
            'log_queue_length': False,
            # data parameters
            'dataset': 'N_MNIST',
            'batchsize': 64,
            'max_spikes_per_bin': 1,
            # training parameters
            'backprop_threshold': None,
            'surrogate_alpha': 2.,
            'input_spike_dropout': 0.,
            'network_spike_dropout': 0.,
            'refractory_dropout': 0.8,
            'momentum_noise': 0.,
            'learning_rate': 1e-3,
            'weight_decay': 0.,
            'epoch': 0,
            'trial': 0,
            # overhead parameters
            'verbose':False,
            'device':'cpu',
            'project_path': None,
            'model_path': None,
            'no_spike_on_outlayer': False
        },
        'overhead': {
            'param_name': 'timestep_size',
            'values': [10000,20000],
            'Fs_train': [128],
            'Fs_test':[128, 64, 32, 16, 8, 4, 2, 1],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'test': {
        'build_params':{
            'neuron_model': 'lif'
        },
        'overhead': {
            'param_name': 'timestep_size',
            'values': [50000, 100000],
            'Fs_train': [128, 8, 4],
            'Fs_test': [128, 64, 32, 16, 8, 4, 2, 1],
            'n_trials': 1,
            'n_epochs': 5,
            'verbose': False
        }
    },
    'mubrain_compare_clamp_low_to_0': {
        'build_params':{
            'timestep_size': 20000,
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128],
            'Fs_test': [128],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'mubrain_compare_quantized_membrane': {
        'build_params':{
            'timestep_size': 20000,
            'threshold': 1
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128],
            'Fs_test': [128],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'mubrain_longer_quantized_membrane_test': {
        'build_params':{
            'timestep_size': 20000,
            'threshold': 1
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128, 8, 4],

            'n_trials': 1,
            'n_epochs': 4,
            'verbose': False
        }
    },
    'mubrain_quantized_membrane_clamped_input': {
        'build_params':{
            'timestep_size': 20000,
            'threshold': 1
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128, 8, 4],

            'n_trials': 1,
            'n_epochs': 4,
            'verbose': False
        }
    },
    'mubrain_longer_quantized_membrane_test_sanity': {
        'build_params':{
            'timestep_size': 20000,
            'threshold': 1
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128],
            'Fs_test': [128],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'test_limiting_spikes_per_bin': {
        'build_params':{
            'timestep_size': 20000,
            'threshold': 0.3
        },
        'overhead': {
            'param_name': 'max_spikes_per_bin',
            'values': [100, 10, 2, 1],
            'Fs_train': [128, 4],
            'Fs_test': [128, 8, 4],
            'n_trials': 1,
            'n_epochs': 3,
            'verbose': False
        }
    },
    'test_binsize_with_1_per_bin': {
        'build_params':{
            'threshold': 0.3,
            'max_spikes_per_bin':1
        },
        'overhead': {
            'param_name': 'timestep_size',
            'values': [2000,5000,10000,20000,50000,100000],
            'Fs_train': [128, 4],
            'Fs_test': [128, 8, 4],
            'n_trials': 1,
            'n_epochs': 3,
            'verbose': False
        },
    },
    '1spike20k_mubrain_lif': {
        'build_params':{
            'timestep_size': 20000,
            'max_spikes_per_bin':1,
            'threshold': 1
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128],
            'Fs_test': [128],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'test_quantizing_membrane': {
        'build_params':{
            'timestep_size': 20000,
            'max_spikes_per_bin':1,
            'threshold': 1,
            'neuron_model': 'mubrain',
            'prioritize_input': True,
            'max_post_output_steps': 10
        },
        'overhead': {
            'param_name': 'quantize_membrane_bits',
            'values': [30, 16, 7, 3],
            'Fs_train': [128],
            'Fs_test': [128],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'test_qnn': {
        'build_params':{
            'timestep_size': 20000,
            'max_spikes_per_bin':1,
            'threshold': 1,
            'neuron_model': 'mubrain',
            'quantize_membrane_bits':6,
            'quantize_weight_bits':4,
            'neuron_model': 'mubrain',
            'prioritize_input': True,
            'max_post_output_steps': 10
        },
        'overhead': {
            'param_name': 'neuron_model',
            'values': ['mubrain', 'lif'],
            'Fs_train': [128, 8, 4],
            'Fs_test': [128, 64, 32, 16, 8, 4, 2],
            'n_trials': 1,
            'n_epochs': 1,
            'verbose': False
        }
    },
    'quant_experiment': {
        'build_params':{
            'max_spikes_per_bin':1,
            'threshold': 1,
            'neuron_model': 'mubrain',
            'quantize_membrane_bits':6,
            'quantize_weight_bits':4,
            'prioritize_input': True,
            'max_post_output_steps': 10
        },
        'overhead': {
            'param_name': 'timestep_size',
            'values': [20000, 50000, 100000],
            'Fs_train': [128, 8, 4],
            'Fs_test': [128, 64, 32, 16, 8, 4, 2, 1],
            'n_trials': 1,
            'n_epochs': 20,
            'verbose': False
        }
    },
    'quant_experiment_membrane_loss': {
        'build_params':{
            'max_spikes_per_bin':1,
            'threshold': 1,
            'neuron_model': 'mubrain',
            'quantize_membrane_bits':6,
            'quantize_weight_bits':4,
            'timestep_size': 50000,
            'prioritize_input': True,
            'max_post_output_steps': 10,
            'acc_fns': ['membrane, spike']
        },
        'overhead': {
            'param_name': 'loss_fn',
            'values': ['membrane_rate', 'rate'],
            'Fs_train': [128, 8, 4],
            'Fs_test': [128, 64, 32, 16, 8, 4,2,1],
            'n_trials': 1,
            'n_epochs': 3,
            'verbose': False
        }
    }
}
