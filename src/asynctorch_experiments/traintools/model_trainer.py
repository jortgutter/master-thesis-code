from asynctorch_experiments.buildtools.model_builder import ModelBuilder
from asynctorch_experiments.buildtools.parameters import BuildParams, ExperimentParams
from torch.utils.data import DataLoader
import os
import numpy as np
import pickle
from asynctorch_experiments.n_mnist.data import N_MNIST 
from torch.optim import Adam 
from torch import Tensor
import matplotlib.pyplot as plt
from tqdm import tqdm
import snntorch.functional as SF
import contextlib
from asynctorch.simulator.async_simulator import AsyncSimulator
from asynctorch_experiments.evaluation.monitor import Monitor, SpikeMonitor
from asynctorch_experiments.buildtools.microbrain.mubrain_state import MubrainIFState
from dataclasses import dataclass, field, asdict
import copy
import torch


class ModelTrainer:
    @staticmethod
    def get_simulator_output(
        input:torch.Tensor,
        build_params:BuildParams, 
        n_neurons:int,
        async_simulator:AsyncSimulator,
        use_membrane:bool = False,
    ):
        # get output spikes
        accum_mem = None
        spk_out = async_simulator(input, dt=build_params.timestep_size)[:, n_neurons-build_params.n_outputs:]
        if use_membrane:
            accum_mem = async_simulator.neuron_state.get_accumulative_state()[:, n_neurons - build_params.n_outputs:]
            
        return spk_out, accum_mem
        
        
    @staticmethod
    def forward(
            data,
            y_true,
            async_simulator:AsyncSimulator,
            spk_loss_fn,
            mem_loss_fn,
            spk_acc_fn,
            mem_acc_fn,
            build_params:BuildParams,
            n_neurons:int,
            device,
        ):
        
        use_membrane_Loss = build_params.loss_fn == 'membrane_rate'
        use_spike_loss = build_params.loss_fn == 'rate'
        
        data = data.to(device)
        y_true = y_true.to(device)
        async_simulator.reset_state() # Reset the state of the simulator (including the state of the neurons)

        # Forward pass
        spks = []
        mems = []
        valid_mems = True
        
        T = data.shape[0]
        
        for t in range(T):
            ts_data = data[t].view(data[t].shape[0], -1)
            spk_out, accum_mem_out = ModelTrainer.get_simulator_output(
                input=ts_data,
                build_params=build_params,
                n_neurons=n_neurons,
                async_simulator=async_simulator,
                use_membrane=use_membrane_Loss
            )
            # save outspikes
            spks.append(spk_out.clone()) 
            
            # calculate membrane loss
            if accum_mem_out is None:
                valid_mems = False
            else:
                mems.append(accum_mem_out.clone())
 
        # get losses and accuracies

        loss_mem = None
        loss_spk = None
        
        acc_mem = None
        acc_spk = None
        
        pred_spk = torch.stack(spks)
        loss_spk = spk_loss_fn(pred_spk, y_true)
        acc_spk = spk_acc_fn(pred_spk, y_true)
        
        if valid_mems:
            pred_mem = torch.stack(mems)
            loss_mem = mem_loss_fn(pred_mem.sum(dim=0), y_true)
            acc_mem = mem_acc_fn(pred_mem, y_true)
        
        return pred_spk, pred_mem, loss_spk, loss_mem, acc_spk, acc_mem, valid_mems
        
    @staticmethod
    def pass_data(
        async_simulator:AsyncSimulator,
        optim,
        dataloader:DataLoader,
        build_params:BuildParams,
        n_neurons:int,
        max_passes:int=1,
        training=True
    ):
        device = build_params.device
        
        accs_spk = []
        accs_mem = []
        losses_spk = []
        losses_mem = []
        batch_sizes = []
        
        spk_loss_fn = SF.ce_rate_loss()
        mem_loss_fn = torch.nn.CrossEntropyLoss()
        
        spk_acc_fn = SF.accuracy_rate
        mem_acc_fn = SF.accuracy_rate
        

        if training:
            ctx = contextlib.nullcontext()
        else:
            ctx = torch.inference_mode()
        
        if training:
            async_simulator.train()
        else:
            async_simulator.eval()
        
        passes = 0
        
        with ctx:
            for data, targets in tqdm(dataloader):
                if passes == max_passes:
                    break
                pred_spk, pred_mem, loss_spk, loss_mem, acc_spk, acc_mem, valid_mems = ModelTrainer.forward(
                    data=data,
                    y_true=targets,
                    async_simulator=async_simulator,
                    mem_loss_fn=mem_loss_fn,
                    spk_loss_fn=spk_loss_fn,
                    spk_acc_fn=spk_acc_fn,
                    mem_acc_fn=mem_acc_fn,
                    build_params=build_params,
                    n_neurons=n_neurons,
                    device=device
                )

                losses_spk.append(loss_spk.item())
                accs_spk.append(acc_spk.item())
                
                if valid_mems:
                    losses_mem.append(loss_mem.item())
                    accs_mem.append(acc_mem.item())
                
                
                # Backward pass
                if training:
                    optim.zero_grad()
                    
                    if build_params.loss_fn == 'rate':
                        loss_spk.backward()
                    elif build_params.loss_fn == 'membrane_rate':
                        loss_mem.backward()
                    
                    optim.step()
                    
                    async_simulator._log_monitors()
                    passes += 1
                

        return torch.stack(accs_spk), torch.stack(accs_mem), torch.stack(losses_spk), torch.stack(losses_mem), torch.stack(batch_sizes), valid_mems
        
    @staticmethod
    def pseudo_run(
        build_params:BuildParams,
        experiment_params:ExperimentParams,
        monitors:Monitor=[],
        n_passes:int=1,
        use_trained=False,
        pseudo_mode='test',
        pseudo_string=''
    ):
        F = build_params.F_train
        device = build_params.device
        
        train_mode = pseudo_mode=='train'
        
        print(f'({device}) Performing a pseudo run (F {F})')
        
        train_data, test_data, collate_fn = N_MNIST.load_data(
            build_params=build_params,
            train=train_mode,
            test=not train_mode
        )
        
        dataloader = DataLoader(
            train_data if train_mode else test_data, 
            batch_size=build_params.batchsize, 
            shuffle=train_mode, 
            collate_fn=collate_fn
        )
        
        if use_trained:
            model_dict = build_params.get_model_file().load()
            optim_dict = build_params.get_optim_file().load()
        else:
            model_dict=None
            optim_dict = None
            
        async_simulator, n_neurons = ModelBuilder.build_model(
            build_params=build_params,
            model_dict=model_dict,
            F_size=F
        )
        
        for monitor in monitors:
            monitor(
                async_simulator, 
                build_params=build_params,
                experiment_params=experiment_params,
                n_samples = n_passes,
                max_microsteps_per_sample=100,
                pseudo_string=pseudo_string
            )
    
        
        if train_mode:
            optim = Adam(
            params=async_simulator.parameters(), 
            lr=build_params.learning_rate, 
            weight_decay=build_params.weight_decay
        )

        
        if train_mode and optim_dict is not None:
            optim.load_state_dict(state_dict=optim_dict)
            # Make sure it's on the right device
            for state_id, state in optim.state.items():
                for k, v in state.items():
                    if isinstance(v, Tensor):
                        state[k] = v.to(device)
        
        accs_spk, accs_mem, losses_spk, losses_mem, batch_sizes, valid_mems = ModelTrainer.pass_data(
            async_simulator=async_simulator,
            optim=optim,
            dataloader=dataloader,
            build_params=build_params,
            n_neurons=n_neurons,
            max_passes=n_passes,
            training=train_mode
        )
        
        mean_acc_spk = sum([a*b for a, b in zip(accs_spk, batch_sizes)]) / sum(batch_sizes)
        mean_loss_spk = sum([a*b for a, b in zip(losses_spk, batch_sizes)]) / sum(batch_sizes)
        print(f'spk - \tacc: {mean_acc_spk:.3f}, loss: {mean_loss_spk:.3f}')
        
        
        if valid_mems:
            mean_acc_mem = sum([a*b for a, b in zip(accs_mem, batch_sizes)]) / sum(batch_sizes)
            mean_loss_mem = sum([a*b for a, b in zip(losses_mem, batch_sizes)]) / sum(batch_sizes)
            print(f'mem - \tacc: {mean_acc_mem:.3f}, loss: {mean_loss_mem:.3f}')

        # plot
        async_simulator._plot_monitors()
        
    @staticmethod
    def train_unit(
        previous_epoch_build_params: BuildParams,
        build_params: BuildParams
    ):
        device = build_params.device
        print(f'({device}) Training (F_train {build_params.F_train}; epoch {build_params.epoch+1})')

        train_data, _, collate_fn = N_MNIST.load_data(
            build_params=build_params,
            train=True,
            test=False
        )
        
        train_dataloader = DataLoader(
            train_data, 
            batch_size=build_params.batchsize, 
            shuffle=True, 
            collate_fn=collate_fn
        )
        
        model_dict, optim_dict = None, None
        
        if previous_epoch_build_params is not None:
            model_dict = previous_epoch_build_params.get_model_file().load()
            optim_dict = previous_epoch_build_params.get_optim_file().load()
        
        async_simulator, n_neurons = ModelBuilder.build_model(
            build_params=build_params,
            model_dict=model_dict
        )
        
        optim = Adam(
            params=async_simulator.parameters(), 
            lr=build_params.learning_rate, 
            weight_decay=build_params.weight_decay
        )

        
        if not optim_dict is None:
            optim.load_state_dict(state_dict=optim_dict)
            # Make sure it's on the right device
            for state_id, state in optim.state.items():
                for k, v in state.items():
                    if isinstance(v, Tensor):
                        state[k] = v.to(device)
        
        accs_spk, accs_mem, losses_spk, losses_mem, batch_sizes, valid_mems = ModelTrainer.pass_data(
            async_simulator=async_simulator,
            optim=optim,
            dataloader=train_dataloader,
            build_params=build_params,
            n_neurons=n_neurons,
            max_passes=-1,
            training=True
        )
            
        build_params.get_model_file().save(async_simulator.state_dict())
        build_params.get_optim_file().save(optim.state_dict())
        
        return accs_spk, accs_mem, losses_spk, losses_mem, valid_mems
    
    @staticmethod
    def test_unit_full_sim(
        build_params:BuildParams,
        F_test:int,
        test_dataloader,
        model_dict
    ) -> tuple[float, float]:
        
        async_simulator, n_neurons = ModelBuilder.build_mubrain_simulation(
            build_params,
            model_dict
        )
        
        accs_spk, accs_mem, losses_spk, losses_mem, batch_sizes, valid_mems = ModelTrainer.pass_data(
            async_simulator=async_simulator,
            optim=None,
            dataloader=test_dataloader,
            build_params=build_params,
            n_neurons=n_neurons,
            max_passes=-1,
            training=False
        )
        
        acc_spk = sum([a*b for a, b in zip(accs_spk, batch_sizes)]) / sum(batch_sizes)
        loss_spk = sum([a*b for a, b in zip(losses_spk, batch_sizes)]) / sum(batch_sizes)
        
        print(f'spk - \tacc: {acc_spk:.3f}')
        
        if valid_mems:
            acc_mem = sum([a*b for a, b in zip(accs_mem, batch_sizes)]) / sum(batch_sizes)
            loss_mem = sum([a*b for a, b in zip(losses_mem, batch_sizes)]) / sum(batch_sizes)
            print(f'mem - \tacc: {acc_mem:.3f}')
        else:
            acc_mem, loss_mem = None, None
            
        return acc_spk, acc_mem, loss_spk, loss_mem, valid_mems
    
        
        
    @staticmethod
    def test_unit(
        build_params:BuildParams,
        F_test:int,
        test_full_sim=False
    ) -> tuple[float, float]:
        
        device = build_params.device
        print(f'({device}) Testing F_test {F_test} (F_train {build_params.F_train}; epoch {build_params.epoch+1})')
        
        _, test_data, collate_fn = N_MNIST.load_data(
            build_params=build_params,
            train=False,
            test=True
        )
        
        test_dataloader = DataLoader(
            test_data, 
            batch_size=build_params.batchsize, 
            shuffle=False, 
            collate_fn=collate_fn
        )
        
        model_dict = build_params.get_model_file().load()
        
        if test_full_sim:
            return ModelTrainer.test_unit_full_sim(
                build_params,
                F_test,
                test_dataloader,
                model_dict
            )
        else:
            
            async_simulator, n_neurons = ModelBuilder.build_model(
                build_params=build_params,
                model_dict=model_dict,
                F_size=F_test
            )
            
            accs_spk, accs_mem, losses_spk, losses_mem, batch_sizes, valid_mems = ModelTrainer.pass_data(
                async_simulator=async_simulator,
                optim=None,
                dataloader=test_dataloader,
                build_params=build_params,
                n_neurons=n_neurons,
                max_passes=-1,
                training=False
            )

            acc_spk = sum([a*b for a, b in zip(accs_spk, batch_sizes)]) / sum(batch_sizes)
            loss_spk = sum([a*b for a, b in zip(losses_spk, batch_sizes)]) / sum(batch_sizes)
            
            print(f'spk - \tacc: {acc_spk:.3f}')
            
            if valid_mems:
                acc_mem = sum([a*b for a, b in zip(accs_mem, batch_sizes)]) / sum(batch_sizes)
                loss_mem = sum([a*b for a, b in zip(losses_mem, batch_sizes)]) / sum(batch_sizes)
                print(f'mem - \tacc: {acc_mem:.3f}')
            else:
                acc_mem, loss_mem = None, None
                
            return acc_spk, acc_mem, loss_spk, loss_mem, valid_mems
        