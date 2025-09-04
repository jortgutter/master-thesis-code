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
        spk_out = async_simulator(input, dt=build_params.timestep_size)[:, n_neurons-build_params.n_outputs:]
        if use_membrane:
            assert build_params.neuron_model == 'mubrain'
            neuron_state: MubrainIFState = async_simulator.neuron_state
            membrane_out = neuron_state.membrane_potentials
            
            return spk_out, membrane_out[:, n_neurons-build_params.n_outputs:]
        else:
            return spk_out, None
        
        
    @staticmethod
    def forward(
            data,
            y_true,
            async_simulator:AsyncSimulator,
            mem_loss_fn,
            spk_loss_fn,
            acc_fn,
            build_params:BuildParams,
            n_neurons:int,
            device,
        ):
        
        use_membrane = build_params.loss_fn == 'membrane_rate'
        gamma=0.95

        data = data.to(device)
        y_true = y_true.to(device)
        async_simulator.reset_state() # Reset the state of the simulator (including the state of the neurons)

        # Forward pass
        spks = []
        mems = []
        delta_mems = []
        
        total_mem_loss = 0
        
        T = data.shape[0]
        for t in range(T):
            discount = 1#gamma ** t
            ts_data = data[t].view(data[t].shape[0], -1)
            spk_out, mem_out = ModelTrainer.get_simulator_output(
                input=ts_data,
                build_params=build_params,
                n_neurons=n_neurons,
                async_simulator=async_simulator,
                use_membrane=use_membrane
            )
            #print('mem out: ',mem_out)
            # save outspikes
            spks.append(spk_out.clone()) 
            # calculate membrane loss
            if use_membrane:
                
                mems.append(mem_out.clone())
                
                # if t > 0:
                #     delta_mem = ( mems[-1]  - (mems[-2]) + spks[-2]) / 2
                    
                #     # print('mem out:', mems[-1][0].detach().cpu().numpy())
                #     # print('has spiked last it:', spks[-2][0].detach().cpu().numpy())
                #     # print('delta mem:', delta_mem[0].detach().cpu().numpy())
                    
                    
                # else:
                delta_mem = mem_out
                delta_mems.append(delta_mem.clone())
                total_mem_loss += discount * mem_loss_fn(delta_mem, y_true)
                
                
            
        if use_membrane:
            delta_mems_pred = torch.stack(delta_mems)
           
            
            # plt.hist(delta_mems_pred.detach().cpu().numpy().flatten())
            # plt.title('membrane hist')
            # plt.show()
            # # for i in range(10):
            # #     plt.plot(spk_out.detach().cpu().numpy()[0,i,:])
            # # plt.title('spikes over time')
            # # plt.show()
            # for i in range(10):
            #     plt.plot(delta_mems_pred.detach().cpu().numpy()[0,i,:])
            # plt.title('membrane over time')
            # plt.show()
        # normalize membrane loss
        if use_membrane:
            mems_pred = torch.stack(mems)
            
           
            mem_loss = mem_loss_fn(mems_pred.sum(dim=0), y_true)
            #total_mem_loss /= T
            
        # get spike loss
        spks_pred = torch.stack(spks)
        spk_loss = spk_loss_fn(spks_pred, y_true)
        
        # combine losses
        if use_membrane:
            loss = mem_loss # total_mem_loss + 0.1 * spk_loss
            acc = acc_fn(mems_pred, y_true)
        else:
            loss = spk_loss
            acc = acc_fn(spks_pred, y_true)
        
        #print(loss)
        
        return spks_pred, y_true, loss, acc
        
        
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
        
        x0, y0 = train_data[0] if train_mode else test_data[0]
        microsteps = x0.shape[0]

        
        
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
        

        mem_loss_fn = torch.nn.CrossEntropyLoss()
        spk_loss_fn = SF.ce_rate_loss()
        accuracy_function = SF.accuracy_rate
        
        accuracies = []
        losses = []
        batch_sizes = []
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
            
            
        loss_fn = SF.ce_rate_loss()
        accuracy_function = SF.accuracy_rate
        
        accuracies = []
        losses = []
        
        if train_mode:
            
            
            
            async_simulator.train()
            
            passes = 0
            
            for data, targets in tqdm(dataloader):
                if passes == n_passes:
                    break
                y_pred, y_true, loss, acc = ModelTrainer.forward(
                    data=data,
                    y_true=targets,
                    async_simulator=async_simulator,
                    mem_loss_fn=mem_loss_fn,
                    spk_loss_fn=spk_loss_fn,
                    acc_fn=accuracy_function,
                    build_params=build_params,
                    n_neurons=n_neurons,
                    device=device
                )

                losses.append(loss.item())
                accuracies.append(acc)
                
                # Backward pass
                
                optim.zero_grad()
                loss.backward()
                optim.step()
                
                async_simulator._log_monitors()
                passes += 1
                
            
            
        else:
            async_simulator.eval()
        
            passes = 0
            
            with torch.inference_mode():
                for data, targets in tqdm(dataloader):
                    if passes == n_passes:
                        break
                    
                    y_pred, y_true, loss, acc = ModelTrainer.forward(
                        data=data,
                        y_true=targets,
                        async_simulator=async_simulator,
                        mem_loss_fn=mem_loss_fn,
                        spk_loss_fn=spk_loss_fn,
                        acc_fn=accuracy_function,
                        build_params=build_params,
                        n_neurons=n_neurons,
                        device=device
                    )

                    losses.append(loss.item())
                    accuracies.append(acc)
                    
                    batch_sizes.append(data.shape[0])
                    
                    
                    async_simulator._log_monitors()
                    passes += 1

            test_acc = sum([a*b for a, b in zip(accuracies, batch_sizes)]) / sum(batch_sizes)
            test_loss = sum([a*b for a, b in zip(losses, batch_sizes)]) / sum(batch_sizes)
            print(f'\tacc: {test_acc:.3f}, loss: {test_loss:.3f}')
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

        mem_loss_fn = torch.nn.CrossEntropyLoss()
        spk_loss_fn = SF.ce_rate_loss()
        accuracy_function = SF.accuracy_rate
        
        accuracies = []
        losses = []
        
        async_simulator.train()
        
        for data, targets in tqdm(train_dataloader):

            y_pred, y_true, loss, acc = ModelTrainer.forward(
                data=data,
                y_true=targets,
                async_simulator=async_simulator,
                mem_loss_fn=mem_loss_fn,
                spk_loss_fn=spk_loss_fn,
                acc_fn=accuracy_function,
                build_params=build_params,
                n_neurons=n_neurons,
                device=device
            )

            losses.append(loss.item())
            accuracies.append(acc)

            # Backward pass
            optim.zero_grad()
            loss.backward()
            optim.step()
            
        build_params.get_model_file().save(async_simulator.state_dict())
        build_params.get_optim_file().save(optim.state_dict())
        
        return np.array(accuracies), np.array(losses)
    
    @staticmethod
    def test_unit_full_sim(
        build_params:BuildParams,
        F_test:int,
        test_dataloader,
        model_dict
    ) -> tuple[float, float]:
        device = build_params.device
        
        mubrain_simulator, n_neurons = ModelBuilder.build_mubrain_simulation(
            build_params,
            model_dict
        )
        
        mem_loss_fn = torch.nn.CrossEntropyLoss()
        spk_loss_fn = SF.ce_rate_loss()
        accuracy_function = SF.accuracy_rate
        
        accuracies = []
        losses = []
        batch_sizes = []
        
        mubrain_simulator.eval()
        
        with torch.inference_mode():
            for data, targets in tqdm(test_dataloader):
                y_pred, y_true, loss, acc = ModelTrainer.forward(
                    data=data,
                    y_true=targets,
                    async_simulator=mubrain_simulator,
                    mem_loss_fn=mem_loss_fn,
                    spk_loss_fn=spk_loss_fn,
                    acc_fn=accuracy_function,
                    build_params=build_params,
                    n_neurons=n_neurons,
                    device=device
                )

                losses.append(loss.item())
                accuracies.append(acc)
                
                batch_sizes.append(data.shape[0])

        test_acc = sum([a*b for a, b in zip(accuracies, batch_sizes)]) / sum(batch_sizes)
        test_loss = sum([a*b for a, b in zip(losses, batch_sizes)]) / sum(batch_sizes)
            
        print(f'\tacc: {test_acc:.3f}')
        return test_acc, test_loss
    
        
        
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
            
            mem_loss_fn = torch.nn.CrossEntropyLoss()
            spk_loss_fn = SF.ce_rate_loss()
            accuracy_function = SF.accuracy_rate
            
            accuracies = []
            losses = []
            batch_sizes = []
            
            async_simulator.eval()
            with torch.inference_mode():
                for data, targets in tqdm(test_dataloader):
                    y_pred, y_true, loss, acc = ModelTrainer.forward(
                        data=data,
                        y_true=targets,
                        async_simulator=async_simulator,
                        mem_loss_fn=mem_loss_fn,
                        spk_loss_fn=spk_loss_fn,
                        acc_fn=accuracy_function,
                        build_params=build_params,
                        n_neurons=n_neurons,
                        device=device
                    )

                    losses.append(loss.item())
                    accuracies.append(acc)
                    batch_sizes.append(data.shape[0])

            test_acc = sum([a*b for a, b in zip(accuracies, batch_sizes)]) / sum(batch_sizes)
            test_loss = sum([a*b for a, b in zip(losses, batch_sizes)]) / sum(batch_sizes)
                
            print(f'\tacc: {test_acc:.3f}')
            return test_acc, test_loss
        