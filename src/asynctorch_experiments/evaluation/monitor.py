from asynctorch.simulator.async_simulator import AsyncSimulator
from asynctorch.nn.architecture.mixed_architecture import MixedArchitecture
from asynctorch.nn.architecture.mixed_architecture import AsyncLayer, AsyncNetwork
from asynctorch.nn.architecture.base_architecture import BaseArchitecture 
from asynctorch_experiments.buildtools.parameters import BuildParams, ExperimentParams
from asynctorch_experiments.buildtools.microbrain.mubrain_state import MubrainIFState
import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np
import types

def get_neuron_shapes(async_simulator:AsyncSimulator):
    network = async_simulator.spike_selector.architecture.async_network
    input_layer = network.input_layer
    layers = network.layers
    n_neurons = network.n_neurons
    n_inputs = network.n_inputs
    neuron_counts = (input_layer.n_neurons-10, 10)

    assert neuron_counts[0] == n_neurons-10
    assert sum(neuron_counts) == n_neurons
    
    return neuron_counts
    
    
class Monitor:
    def __init__(
        self, 
        subject, 
        build_params:BuildParams, 
        experiment_params:ExperimentParams,
        n_samples=20,
        max_microsteps_per_sample=100,
        pseudo_string=''
    ):
        self.n_samples=20
        self.buffer_size=n_samples*max_microsteps_per_sample
        self.subject = subject
        self.n_inputs=self.subject.spike_selector.architecture.async_network.n_inputs
        self.build_params=build_params
        self.experiment_params=experiment_params
        self.registered=False
        self.name='abstract_monitor'
        self.figure_path = experiment_params.get_figure_folder_path()
        self.pseudo_string=pseudo_string
        self.sample_starts = [0]
        
    def __post_init__(self):

        if not self.registered:
            self.register_monitor()
            self.register_functionality()
        self.registered=True

    def get_plot_name(self):
        return f'{self.name}_{self.pseudo_string}'

    def get_plots(self):
        return  []

    def log_hook(subject):
        
        for monitor in subject._monitor_names:
            subject._monitors[monitor].log()

    def plot_hook(subject):

        print('plotting monitors...')
        subplot_size = 4
        for monitor_name in subject._monitor_names:
            monitor: Monitor = subject._monitors[monitor_name]
            
            

            
            plot_func_arr = monitor.get_plots()
            print(f'{monitor_name}:')
            if len(plot_func_arr) >0:
                subplot_shape = plot_func_arr.shape
                fig,axs = plt.subplots(*subplot_shape, figsize = [subplot_shape[1]*subplot_size, subplot_shape[0]*subplot_size])
                if subplot_shape[0] * subplot_shape[1] > 1:
                    if subplot_shape[0] == 1:
                        i=0
                        for j, ax in enumerate(axs):
                            plot_func_arr[i,j](ax, fig)
                    elif subplot_shape[1] == 1:
                        j=0
                        for i, ax in enumerate(axs):
                            plot_func_arr[i,j](ax, fig)
                    else:
                        for i in range(subplot_shape[0]):
                            for j in range(subplot_shape[1]):
                                ax = axs[i,j]
                                plot_func_arr[i,j](ax, fig)
                else:
                    plot_func_arr[0,0](axs, fig)
                plt.tight_layout()
                param_name = monitor.experiment_params.param_name
                param_val = monitor.build_params.get_value(param_name)
                plt.suptitle(f'{param_name}: {param_val}')
                build_param_hash = monitor.build_params.hash()
                plot_name = monitor.get_plot_name()
                plot_file = monitor.figure_path.file(f'{plot_name}_{param_name}={param_val}_{build_param_hash}', extension='png')
                plot_file.save(None, force_create_path=True)
                plt.show()

    def getter_hook(subject):
        return subject._monitor_names, subject._monitors

    def register_monitor(self):
        monitor_name = self.name
        print(f'Registring {monitor_name}')
        subject=self.subject
        if not hasattr(subject, '_monitor_names'):
            subject._monitor_names = []
            subject._monitors = {}
        if self.name not in subject._monitor_names:
            subject._monitor_names.append(self.name)
            subject._monitors[self.name]=self
            subject._log_monitors = lambda: Monitor.log_hook(subject)
            subject._plot_monitors = lambda: Monitor.plot_hook(subject)
            subject._get_monitors = lambda: Monitor.getter_hook(subject)
            

    def register_functionality(self):
        pass
        
    def is_init(self):
        pass
            
    def deregister(self):
        subject = self.subject
        if hasattr(subject, '_monitor_names'):
            subject.monitors.remove(self.name)
            subject.monitors[self.name] = None
            

    def log(self):
        pass
    
    def plot(self):
        pass
    

class InputMonitor(Monitor):
    neuron_state:MubrainIFState = None
    def __init__(
        self, 
        subject, 
        build_params:BuildParams, 
        experiment_params:ExperimentParams,
        n_samples=10,
        max_microsteps_per_sample=100,
        pseudo_string=''
    ):
        super().__init__(
            subject,
            build_params,
            experiment_params,
            n_samples=n_samples,
            pseudo_string=pseudo_string,
            max_microsteps_per_sample=max_microsteps_per_sample
        )
        self.n_plot_rows = 5
        self.neuron_counts = get_neuron_shapes(subject)
        self.n_neurons = sum(self.neuron_counts)
        print(f'neuron total: {self.n_neurons}')
        self.buffer_idx = 0
        self.done_logging=False
        self.name = 'input monitor'
        self.current_buffer = torch.zeros((self.buffer_size, self.n_neurons), requires_grad=False)
        self.input_buffer = torch.zeros((self.buffer_size, self.n_inputs), requires_grad=False)
        self.log_currents = type(self.subject.neuron_state) == MubrainIFState

        
        original_forward = subject.forward  # Save original method

        def wrapper(subject, x, *args, **kwargs):
            
            self._log_input(x)  # Call your custom logic
            return original_forward(x, *args, **kwargs)  # Call original forward

        self.subject.forward = wrapper.__get__(subject, subject.__class__)  # Bind wrapper method
                    
        # wrap neuron state forward:
        orig_ns_forward = subject.neuron_state.forward
        def ns_wrapper(subject, I_new, n_I_new, *args, **kwargs):

            self._log_currents(I_new, n_I_new)  # Call your custom logic
            return orig_ns_forward(I_new, n_I_new, *args, **kwargs)  # Call original forward

        self.subject.neuron_state.forward = ns_wrapper.__get__(subject, subject.__class__)
                    
        super().__post_init__()
        
    def _log_input(self, x):
        
        if not self.done_logging:
            self.input_buffer[self.buffer_idx] = x[0].clone()

    def _log_currents(self, I_new, n_I_new):
        if self.log_currents and not self.done_logging:
                self.current_buffer[self.buffer_idx] = I_new[0].clone()
        self.buffer_idx+=1
        
        self.buffer_idx = min(self.buffer_idx+1, self.buffer_size-1)

        if self.buffer_idx ==  self.buffer_size-1 or len(self.sample_starts)>self.n_samples:
            self.done_logging=True



    def is_init(self):
        if not self.log_currents:
            return True
        return self.neuron_state is not None
        
    def attempt_init(self):
        if self.log_currents:
            neuron_state:MubrainIFState=self.subject.neuron_state
            
            if neuron_state.is_init():
                self.neuron_state = neuron_state
                # architecture: MixedArchitecture = subject.spike_selector.architecture
                # network:AsyncNetwork = architecture.async_network
                # self.input_layer = network.input_layer

                # self.network_layers: nn.ModuleList[AsyncLayer] = network.layers
                # self.n_layers = len(self.network_layers)

    def log(self):

        if not self.is_init():
            self.attempt_init()
        self.sample_starts.append(self.buffer_idx)
        

            
    def get_draw_function(self,row, col):
        

        data = self.input_buffer[:self.buffer_idx,:]

        currents = self.current_buffer[:self.buffer_idx, :]

        n_samples = len(self.sample_starts)-1

        xs = self.sample_starts[:-1]
        xlabels  = np.arange(1, n_samples+1)
        
        if type(data) == torch.Tensor:
            data = data.detach().cpu().numpy()

        
        if col ==0:
            name = self.names[0]
            def draw(ax, fig):

                im = ax.imshow(data.T, aspect='auto')
                ax.set_title(f'{name}')
                ax.set_xlabel('samples')
                ax.set_ylabel('input channel')
                ax.set_xticks(xs, labels=xlabels)
                fig.colorbar(im, ax=ax)  
            
        if col == 1:
            name=self.names[1]
            if type(currents) == torch.Tensor:
                currents = currents.detach().cpu().numpy()
            def draw(ax, fig):

                im = ax.imshow(currents.T, aspect='auto')
                ax.set_title(f'{name}')
                ax.set_xlabel('samples')
                ax.set_ylabel('neurons')
                ax.set_xticks(xs, labels=xlabels)
                fig.colorbar(im, ax=ax)  
            
            
            

        
        return draw
    
    def get_plots(self):
        self.ts = np.arange(0, self.buffer_idx) 
        
        
        self.n_cols = 2 if self.log_currents else 1
        self.n_rows = 1
        self.names = ['network input spikes', 'neuron input currents']
        #self.data = [self.membrane_prespike_buffer[0], self.membrane_buffer[0], self.spike_buffer[0]]

        draw_functions = np.array([[self.get_draw_function(row, col) for col in range(self.n_cols)] for row in range(self.n_rows)], dtype=object)
        return np.array(draw_functions, dtype=object)

class WeightMonitor(Monitor):
    def __init__(
        self, 
        subject, 
        build_params:BuildParams, 
        experiment_params:ExperimentParams,
        n_samples=10,
        max_microsteps_per_sample=100,
        pseudo_string='',
    ):
        super().__init__(
            subject,
            build_params,
            experiment_params,
            n_samples=n_samples,
            pseudo_string=pseudo_string,
            max_microsteps_per_sample=max_microsteps_per_sample
        )
        self.n_plot_rows = 5
        self.neuron_counts = get_neuron_shapes(subject)
        self.buffer_idx = 0
        self.done_logging=False
        self.name = 'weight monitor'
        self.input_weight_buffer = None
        self.network_weight_buffers=None
        self.spike_buffer = None
        self.membrane_buffer=None
        self.membrane_prespike_buffer=None
        super().__post_init__()
        
    def log(self):
        if not self.is_init():
            self.attempt_init()
        subject = self.subject
        if self.is_init() and subject.is_init() and not self.done_logging:
            subject = self.subject
            # weights
            self.input_weight_buffer[self.buffer_idx] = self.input_layer.module.weight.data.detach().clone()
            self.input_weight_buffer_quant[self.buffer_idx] = self.input_layer.module.quant_weight().value.detach().clone()
            for i, layer in enumerate(self.network_layers):
                w = layer.module.weight.data.detach().clone()
                w_q = layer.module.quant_weight().value.detach().clone()
                self.network_weight_buffers[i][self.buffer_idx] = w
                self.network_weight_buffers_quant[i][self.buffer_idx] = w_q

        # advance buffer idx
        self.buffer_idx = min(self.buffer_idx+1, self.buffer_size-1)
        if self.buffer_idx ==  self.buffer_size-1:
            self.done_logging=True
            

            
        

    def attempt_init(self):
        subject:AsyncSimulator=self.subject
        if subject.is_init():
            architecture: MixedArchitecture = subject.spike_selector.architecture
            network:AsyncNetwork = architecture.async_network
            self.input_layer = network.input_layer
            input_shape = self.input_layer.module.weight.data.shape
            self.network_layers: nn.ModuleList[AsyncLayer] = network.layers
            self.n_layers = len(self.network_layers)
            network_shapes = [layer.module.weight.data.shape for layer in self.network_layers]
            
            self.input_weight_buffer = torch.zeros((self.n_samples, *input_shape), requires_grad=False)
            self.input_weight_buffer_quant = torch.zeros((self.n_samples, *input_shape), requires_grad=False)
            self.network_weight_buffers = [torch.zeros((self.n_samples, *shape), requires_grad=False) for shape in network_shapes]
            self.network_weight_buffers_quant = [torch.zeros((self.n_samples, *shape), requires_grad=False) for shape in network_shapes]

    
    def get_draw_function(self,row, col):

        xs = np.arange(1, self.n_rows+1)
        xlabels=xs
        

        capture_idx = xs[row]
        
        if col == 0:
            # inout weights
            data = self.input_weight_buffer
            name = self.names[0]
        elif col == 1:
            data = self.input_weight_buffer_quant
            name = f'{self.names[0]} (quant)'

                
        else:
            if col %2 == 0:
                data = self.network_weight_buffers[col//2-1]
                name = self.names[1][col//2-1]
            else:
                data = self.network_weight_buffers_quant[col//2-1]
                name = f'{self.names[1][col//2-1]} (quant)'
            
        def draw(ax,fig):
            ax.hist(data[capture_idx].flatten(), bins=128)
            ax.set_title(f'{name} (capture {capture_idx})')
            
        
        return draw
        
    
    
    def get_plots(self):
        self.ts = np.arange(0, self.buffer_idx) 

        
        neuron_cumsum = np.cumsum(self.neuron_counts)
        
        self.starts = [0, *neuron_cumsum[:-1]]
        self.n_cols = (len(self.network_layers)+1)*2
        self.n_rows = 3
        self.names = ['input weights', [f'layer {i} weights' for i in range(self.n_layers)]]
        #self.data = [self.membrane_prespike_buffer[0], self.membrane_buffer[0], self.spike_buffer[0]]
        self.stops=neuron_cumsum 
        draw_functions = np.array([[self.get_draw_function(row, col) for col in range(self.n_cols)] for row in range(self.n_rows)], dtype=object)
        return np.array(draw_functions, dtype=object)
    
    def is_init(self):
        return self.input_weight_buffer is not None
        

class SpikeMonitor(Monitor):

    
    def __init__(
        self, 
        subject, 
        build_params:BuildParams, 
        experiment_params:ExperimentParams,
        n_samples=10,
        max_microsteps_per_sample=100,
        pseudo_string=''
    ):
        super().__init__(
            subject,
            build_params,
            experiment_params,
            n_samples=n_samples,
            pseudo_string=pseudo_string,
            max_microsteps_per_sample=max_microsteps_per_sample
        )
        self.neuron_counts = get_neuron_shapes(subject)
        self.buffer_idx = 0
        self.done_logging=False
        self.name = 'spike monitor'
        self.spike_buffer=None
        self.membrane_buffer=None
        self.membrane_prespike_buffer=None

        super().__post_init__()
        

    def register_functionality(self):

        ns=self.subject.neuron_state
        original_ns_forward = ns.forward  # Save original method

        def ns_forward_wrapper(ns, I_new, n_I_new, *args, **kwargs):
            
            
            result =  original_ns_forward(I_new, n_I_new, *args, **kwargs)  # Call original forward
            self._log(ns)  # Call your custom logic

            return result
        ns.forward = ns_forward_wrapper.__get__(ns, ns.__class__)  # Bind wrapper method
                    
    def _log(self, neuron_state):
        if self.is_init() and not self.done_logging:
            self.spike_buffer[self.buffer_idx] = neuron_state.spike_log.clone()
            self.membrane_buffer[self.buffer_idx] = neuron_state.mem_logs.clone()
            self.membrane_prespike_buffer[self.buffer_idx] = neuron_state.pre_mem_logs.clone()
        self.buffer_idx+=1
        self.buffer_idx = min(self.buffer_idx, self.buffer_size-1)
        if self.buffer_idx ==  self.buffer_size-1:
            self.done_logging=True
            
        
    def attempt_init(self):
        subject=self.subject
        if subject.is_init():
            neuron_state = subject.neuron_state
            self.spike_buffer = torch.zeros((self.buffer_size, subject.spike_counts.shape[1]), requires_grad=False)
            self.membrane_buffer = torch.zeros((self.buffer_size, neuron_state.membrane_potentials.shape[1]), requires_grad=False)
            self.membrane_prespike_buffer = torch.zeros((self.buffer_size, neuron_state.membrane_potentials.shape[1]), requires_grad=False)
            print(f'initializing membrane buffer ({self.buffer_size}x{neuron_state.membrane_potentials.shape[1]})')
                
        
    def log(self):
        if not self.is_init():
            self.attempt_init()
        self.sample_starts.append(self.buffer_idx)


            
    def is_init(self):
        return self.spike_buffer is not None
        

    
    
    def get_draw_function(self,row, col):
        start = self.starts[col]
        stop = self.stops[col]
        ts = self.ts
        xs = self.sample_starts[:-1]
        xlabels=np.arange(1, len(self.sample_starts))


        layer = col
        if row  == 0 :
            data = self.data[0][ts, start:stop]

            if type(data) == torch.Tensor:
                data = data.detach().numpy()
            def draw(ax, fig):
                ax.plot(data, alpha = 0.3)
                ax.set_title(f'{self.names[0]}\n(layer {layer})')
                ax.set_xticks(xs, labels=xlabels) 
        elif row == 1:
            data = self.data[1][ts, start:stop]
            if type(data) == torch.Tensor:
                data = data.detach().numpy()
                
            def draw(ax, fig):
                ax.plot(ts, data, alpha = 0.3)
                ax.set_title(f'{self.names[1]}\n(layer {layer})')
                ax.set_xticks(xs, labels=xlabels)
                
                
                
        elif row == 2:
            data = self.data[0][ts, start:stop]
            if type(data) == torch.Tensor:
                data = data.detach().numpy()
            data[data > 2] = 2
            spikedata = self.data[2][ts, start:stop]
            if type(spikedata) == torch.Tensor:
                spikedata = spikedata.detach().numpy()
            spikes = np.where(spikedata>0)

            def draw(ax, fig):
                
                im = ax.imshow(data.T, aspect='auto')
                ax.scatter(spikes[0], spikes[1], s=20, marker='o', facecolors='none', edgecolors='r')
                ax.set_xticks(xs, labels=xlabels)
                ax.set_title(f'{self.names[0]}\n(layer {layer})')
                fig.colorbar(im, ax=ax)  

        elif row == 3:
            data = self.data[1][ts, start:stop].detach().numpy()
            data[data > 2]= 2
            spikedata = self.data[2][ts, start:stop]
            if type(spikedata) == torch.Tensor:
                spikedata = spikedata.detach().numpy()
            spikes = np.where(spikedata>0)

            
            def draw(ax, fig):
                im = ax.imshow(data.T, aspect='auto')
                ax.scatter(spikes[0], spikes[1], s=20, marker='o', facecolors='none', edgecolors='r')
                ax.set_title(f'{self.names[1]}\n(layer {layer})')
                ax.set_xticks(xs, labels=xlabels)
                fig.colorbar(im, ax=ax)  
                

                

        elif row == 4:
            data=self.data[0][ts, start:stop]
            if type(data) == torch.Tensor:
                data = data.detach().numpy()
            def draw(ax, fig):
                im = ax.hist(data.flatten(), bins=128)
                ax.set_title(f'{self.names[0]}\n(layer {layer})')
                ax.set_ylim(top=100)

        elif row == 5:
            data=self.data[1][ts, start:stop]
            if type(data) == torch.Tensor:
                data = data.detach().numpy()
            def draw(ax, fig):
                im = ax.hist(data.flatten(), bins=128)
                ax.set_title(f'{self.names[1]}\n(layer {layer})')
                ax.set_ylim(top=100)
        elif row == 6:
            
            data = self.data[2][ts, start:stop]
            if type(data) == torch.Tensor:
                data = data.detach().numpy()
                
            spikes = np.where(data>0)
            def draw(ax, fig):
                ax.scatter(spikes[0], spikes[1], s=4)
                ax.set_title(f'{self.names[2]}\n(layer {layer})')
                ax.set_xticks(xs, labels=xlabels)
        else:
            draw = None

                
        return draw
    
    def get_plots(self):
        self.ts = np.arange(0, self.buffer_idx) 
        neuron_cumsum = np.cumsum(self.neuron_counts)
        self.starts = [0, *neuron_cumsum[:-1]]
        self.n_cols = len(self.neuron_counts)
        self.n_rows = 7

        
        

        self.data = [self.membrane_prespike_buffer, self.membrane_buffer, self.spike_buffer]

        
        self.names = ['nonquantized membrane', 'quantized membrane', 'spike count']
        self.stops=neuron_cumsum 
        draw_functions = np.array([[self.get_draw_function(row, col) for col in range(self.n_cols)] for row in range(self.n_rows)], dtype=object)
        return np.array(draw_functions, dtype=object)
    
    
    

    