from typing import List, Union
import torch
import math

from asynctorch.nn.neuron.lif_state import LIFFunction, LIFState
from asynctorch.utils.surrogate import SurrogateThresholdFunction
from collections import namedtuple


class StateQuantTest(torch.autograd.Function):
    """Wrapper function for state_quant"""

    @staticmethod
    def forward(ctx, input_, levels):

        device = input_.device
        levels = levels.to(device)
        size = input_.size()
        input_ = input_.flatten()

        # Broadcast mem along new direction same # of times as num_levels
        repeat_dims = torch.ones(len(input_.size())).tolist()
        repeat_dims.append(len(levels))
        repeat_dims = [int(item) for item in repeat_dims]
        repeat_dims = tuple(repeat_dims)
        input_ = input_.unsqueeze(-1).repeat(repeat_dims)

        # find closest valid quant state
        idx_match = torch.min(torch.abs(levels - input_), dim=-1)[1]
        quant_tensor = levels[idx_match]

        return quant_tensor.reshape(size)

    # STE
    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        return grad_input, None

def state_quant_test(
    num_bits=8,
    uniform=True,
    thr_centered=True,
    threshold=1,
    lower_limit=0,
    upper_limit=0.2,
    multiplier=None,
):
    """Quantization-Aware Training with spiking neuron states.

    **Note: for weight quantization, we recommend using Brevitas or
    another pre-existing PyTorch-friendly library.**

    Uniform and non-uniform quantization can be applied in various
    modes by specifying ``uniform=True``.

    Valid quantization levels can be centered about 0 or threshold
    by specifying ``thr_centered=True``.

    ``upper_limit`` and ``lower_limit`` specify the proportion of how
    far valid levels go above and below the positive and negative threshold/
    E.g., upper_limit=0.2 means the maximum valid state is 20% higher
    than the value specified in ``threshold``.

    Example::

        import torch
        import snntorch as snn
        from snntorch.functional import quant

        beta = 0.5
        thr = 5

        # set the quantization parameters
        q_lif = quant.state_quant(num_bits=4, uniform=True, threshold=thr)

        # specifying state_quant applies state-quantization to the
        # hidden state(s) automatically
        lif = snn.Leaky(beta=beta, threshold=thr, state_quant=q_lif)

        rand_input = torch.rand(1)
        mem = lif.init_leaky()

        # forward-pass for one step
        spk, mem = lif(rand_input, mem)

    Note: Quantization-Aware training is focused on modelling a
    reduced precision network, but does not in of itself accelerate
    low-precision models.
    Hidden states are still represented as full precision values for
    compatibility with PyTorch.
    For accelerated performance or constrained-memory, the model should
    be exported to a downstream backend.


    :param num_bits: Number of bits to quantize state variables to,
        defaults to ``8``
    :type num_bits: int, optional

    :param uniform: Applies uniform quantization if specified, non-uniform
        if unspecified, defaults to ``True``
    :type uniform: Bool, optional

    :param thr_centered: For non-uniform quantization, specifies if valid
        states should be centered (densely clustered) around the threshold
        rather than at 0, defaults to ``True``
    :type thr_centered: Bool, optional

    :param threshold: Specifies the threshold, defaults to ``1``
    :type threshold: float, optional

    :param lower_limit: Specifies how far below (-threshold) the lowest
        valid state can be, i.e., (-threshold - threshold*lower_limit),
        defaults to ``0``
    :type lower_limit: float, optional

    :param upper_limit: Specifies how far above (threshold) the highest
        valid state can be, i.e., (threshold + threshold*upper_limit),
        defaults to ``0.2``
    :type upper_limit: float, optional

    :param multiplier: For non-uniform distributions, specify the base
        of the exponential. If ``None``, an appropriate value is set
        internally based on ``num_bits``, defaults to ``None``
    :type multiplier: float, optional

    """
    #print(f'=== state quantizer ===:')
    num_levels = 2 << num_bits - 1
    print(f'state quantizer: num levels: {num_levels}, num bits: {num_bits}')
    # linear / uniform quantization - ignores thr_centered
    if uniform:
        min_lvl = -threshold - threshold * lower_limit
        max_lvl = threshold + threshold * upper_limit
        
        levels = torch.linspace(
            min_lvl,
            max_lvl,
            num_levels,
        )
        
        #print(f'quant levels: {levels}')

    # exponential / non-uniform quantization
    else:
        if multiplier is None:
            if num_bits == 1:
                multiplier = 0.05
            if num_bits == 2:
                multiplier = 0.1
            elif num_bits == 3:
                multiplier = 0.3
            elif num_bits == 4:
                multiplier = 0.5
            elif num_bits == 5:
                multiplier = 0.7
            elif num_bits == 6:
                multiplier = 0.9
            elif num_bits == 7:
                multiplier = 0.925
            elif num_bits > 7:
                multiplier = 0.95

        # asymmetric: shifted to threshold
        if thr_centered:
            max_val = threshold + (
                threshold * upper_limit
            )  # maximum level that can be reached
            min_val = -(
                threshold + (threshold * lower_limit)
            )  # minimum level that can be reached

            num_levels = 2 << num_bits - 1  # total number of levels

            overall_range = max_val - min_val  # range of number of levels

            lower_range = threshold - min_val  # levels below the threshold
            upper_range = max_val - threshold  # levels above the threshold

            lower_percent = (
                lower_range / overall_range
            )  # percent +66 the threshold
            upper_percent = (
                upper_range / overall_range
            )  # percent above the threshold

            lower_bits = math.floor(
                num_levels * lower_percent
            )  # how many levels lower than the threshold
            upper_bits = (
                num_levels - lower_bits
            )  # how many bits above the threshold

            lower_summation = 0
            store_val = []
            if lower_bits != 0:

                for j in reversed(
                    range(lower_bits)
                ):  # figure out how much the summation travels
                    lower_curr = multiplier ** j
                    lower_summation += multiplier ** j

                lower_room = lower_summation / lower_range
                min_temp_sum = min_val
                # store_val.append(min_temp_sum)

                for j in range(lower_bits):
                    lower_curr = multiplier ** j
                    store_val.append(min_temp_sum)
                    min_temp_sum += lower_curr / lower_room
                    # store_val.append(min_temp_sum)

            if upper_bits != 0:

                upper_summation = 0
                for j in reversed(range(upper_bits)):
                    upper_curr = multiplier ** j
                    upper_summation += multiplier ** j

                upper_room = upper_summation / upper_range

                max_temp_sum = threshold
                diff_store_val = []
                # store_val.append(max_temp_sum)
                for j in reversed(range(upper_bits)):
                    upper_curr = multiplier ** j
                    # store_val.append(max_temp_sum)
                    max_temp_sum += upper_curr / upper_room
                    store_val.append(max_temp_sum)

                # store_val.append(max_temp_sum)
            levels = torch.tensor([x for x in store_val])

        # centered about zero
        else:
            max_val = threshold + (
                threshold * upper_limit
            )  # maximum level that can be reached
            min_val = -(
                threshold + (threshold * lower_limit)
            )  # minimum level that can be reached

            num_levels = 2 << num_bits - 1  # total number of levels

            overall_range = max_val - min_val  # range of number of levels

            lower_range = 0 - min_val  # levels below the threshold
            upper_range = max_val - 0  # levels above the threshold

            lower_percent = (
                lower_range / overall_range
            )  # percent +66 the threshold
            upper_percent = (
                upper_range / overall_range
            )  # percent above the threshold

            lower_bits = math.floor(
                num_levels * lower_percent
            )  # how many levels lower than the threshold
            upper_bits = (
                num_levels - lower_bits
            )  # how many bits above the threshold

            lower_summation = 0
            store_val = []

            if lower_bits != 0:

                for j in reversed(
                    range(lower_bits)
                ):  # figure out how much the summation travels
                    lower_curr = multiplier ** j
                    lower_summation += multiplier ** j

                lower_room = lower_summation / lower_range

                min_temp_sum = min_val
                # store_val.append(min_temp_sum)

                for j in range(lower_bits):
                    lower_curr = multiplier ** j
                    store_val.append(min_temp_sum)
                    min_temp_sum += lower_curr / lower_room

                    # store_val.append(min_temp_sum)

            if upper_bits != 0:

                upper_summation = 0
                for j in reversed(range(upper_bits)):
                    upper_curr = multiplier ** j
                    upper_summation += multiplier ** j

                upper_room = upper_summation / upper_range

                max_temp_sum = 0
                diff_store_val = []
                # store_val.append(max_temp_sum)
                for j in reversed(range(upper_bits)):
                    upper_curr = multiplier ** j
                    max_temp_sum += upper_curr / upper_room
                    store_val.append(max_temp_sum)

                # store_val.append(max_temp_sum)

            levels = torch.tensor([x for x in store_val])
            

    def inner(x):
        return StateQuantTest.apply(x, levels)

    return inner
    
class MubrainIFFunction(LIFFunction):
    @staticmethod
    def forward(ctx, 
                membrane_potentials: torch.Tensor, 
                membrane_threshold: torch.Tensor, 
                spike_grad: SurrogateThresholdFunction, 
                state_quant,
                backprop_threshold: Union[float, None]): # None means no thresholding

        # quantize state
        mem_quant = state_quant(membrane_potentials)
        
        check_membrane = membrane_potentials - membrane_threshold + 1e-6
        
        check_membrane_quant = mem_quant - membrane_threshold + 1e-6
        
        #print(f'membrane checks: theshold:{membrane_threshold[0]}')
        #print(check_membrane.min(), check_membrane.max())
        if backprop_threshold is not None:
            mask_membrane = check_membrane_quant >= backprop_threshold
            check_membrane_backwards = check_membrane * mask_membrane
            ctx.save_for_backward(check_membrane_backwards.to_sparse())
        else:
            ctx.save_for_backward(check_membrane)
        ctx.spike_grad = spike_grad

        # >> Check thresholds and spike
        spk: torch.Tensor = spike_grad.forward(check_membrane_quant)
        
        return spk, membrane_potentials, mem_quant
    
    @staticmethod
    def backward(ctx, dL_dspk: torch.Tensor, a, b):
        check_membrane, = ctx.saved_tensors
        spike_grad = ctx.spike_grad

        if check_membrane.is_sparse:
            dspk_dmem = torch.zeros_like(dL_dspk)
            dspk_dmem[check_membrane._indices().unbind()] = spike_grad.backward(check_membrane._values())
        else:
            dspk_dmem = spike_grad.backward(check_membrane)

        dL_dmembrane_potentials = dL_dspk * dspk_dmem

        return dL_dmembrane_potentials, None, None, None, None

    
    
class MubrainIFState(LIFState):
    membrane_potentials: torch.Tensor  # shape = (batch_size, n_neurons)
    pre_spike_membrane_potentials: torch.Tensor  # shape = (batch_size, n_neurons)
    is_refrac: torch.Tensor  # shape = (batch_size, n_neurons)

    def __init__(
        self,
        neurons_per_layer: List[int],
        tau_m: Union[torch.Tensor, float],
        membrane_threshold: Union[torch.Tensor, float],
        spike_grad,
        device: torch.device,
        *args,
        apply_refrac: bool = True,
        refrac_dropout: float = 0.0,
        backprop_threshold = None, 
        n_membrane_bits=8,
        output_spikes=True,
        **kwargs,
    ):
        print(f'attempting to init MubrainIFState')

        super().__init__(      
            neurons_per_layer,
            tau_m,
            membrane_threshold,
            spike_grad,
            device,
            *args,
            apply_refrac=apply_refrac,
            refrac_dropout=refrac_dropout,
            backprop_threshold=backprop_threshold, 
            **kwargs
        )
        
        self.state_quant = state_quant_test(
            num_bits = n_membrane_bits,
            thr_centered=True, 
            threshold=membrane_threshold, 
            upper_limit=1.,
            lower_limit=-1.
        )
        self.n_out_neurons = neurons_per_layer[-1]
        
        if not isinstance(tau_m, torch.Tensor):
            tau_m = torch.full((self.n_neurons,), tau_m, dtype=torch.float, device=device)
        if not isinstance(membrane_threshold, torch.Tensor):
            membrane_threshold = torch.full((self.n_neurons,), membrane_threshold, dtype=torch.float, device=device)

        if not torch.all(tau_m > 0):
            raise ValueError("tau_m must be positive")
        if len(membrane_threshold.shape) != 1:
            raise ValueError("membrane_threshold must be 1D")
        if tau_m.shape != membrane_threshold.shape:
            raise ValueError("tau_m and membrane_threshold must have same shape")
        self.output_spikes=output_spikes
        self.membrane_threshold = membrane_threshold
        self.tau_m_inversed = tau_m.pow(-1)
        self.spike_grad = spike_grad  # surrogate gradient for spike function
        self.refrac_dropout = refrac_dropout
        self.apply_refrac = apply_refrac
        self.backprop_threshold = backprop_threshold
        self.n_membrane_bits=n_membrane_bits
        if not self.output_spikes:
            self.membrane_threshold[-self.n_out_neurons:] = 1000
        
        #print('trehsolds: ', self.membrane_threshold)

        self._reset_state()

    def is_init(self) -> bool:
        return self.membrane_potentials is not None

    def _init_state(self, batch_size: int):
        if self.is_init():
            raise RuntimeError("Cannot initialize state twice")
        self.membrane_potentials = torch.zeros((batch_size, self.n_neurons), dtype=torch.float, device=self.device)
        if self.apply_refrac:
            self.is_refrac = torch.zeros_like(self.membrane_potentials, dtype=torch.bool)
        self.pre_spike_membrane_potentials = torch.zeros_like(self.membrane_potentials, dtype=torch.float)
        self.accumulative_membrane_potentials = torch.zeros_like(self.membrane_potentials, dtype=torch.float)

    def _reset_state(self):
        self.membrane_potentials = None
        if self.apply_refrac:
            self.is_refrac = None
        self.pre_spike_membrane_potentials = None
        self.accumulative_membrane_potentials = None

    def _detach_state(self):
        if self.is_init():
            #self.membrane_potentials = self.membrane_potentials.detach()
            if self.apply_refrac:
                self.is_refrac = self.is_refrac.detach()
            #self.pre_spike_membrane_potentials = self.pre_spike_membrane_potentials.detach()

    def get_pre_spike_state(self) -> torch.Tensor:
        return self.pre_spike_membrane_potentials
    
    def get_post_spike_state(self) -> torch.Tensor:
        return self.membrane_potentials

    def get_accumulative_state(self) -> torch.Tensor:
        return self.accumulative_membrane_potentials

    def step_dynamics(self, dt: float):
        
        # >> Reset refractory period, and pre-spike membrane potential
        if self.apply_refrac:
            self.is_refrac = torch.zeros_like(self.membrane_potentials, dtype=torch.bool)
        self.pre_spike_membrane_potentials = torch.zeros_like(self.membrane_potentials, dtype=torch.float)

    def forward(self, I_new: torch.Tensor, n_I_new: torch.Tensor) -> torch.Tensor:
        if not self.is_init():
            raise RuntimeError("State module not initialized")

        # >> Add current
        self.I_new = I_new
        
        if self.apply_refrac:
            membrane_potentials = (self.membrane_potentials + I_new) * ~self.is_refrac
            self.accumulative_membrane_potentials += (I_new * ~self.is_refrac)
        else:
            membrane_potentials = self.membrane_potentials + I_new
            self.accumulative_membrane_potentials += I_new

        # >> Check thresholds and spike
        spk, check_membrane, check_membrane_quant = MubrainIFFunction.apply(
            membrane_potentials, 
            self.membrane_threshold, 
            self.spike_grad, 
            self.state_quant,
            self.backprop_threshold
        )

        # >> Update membrane potential, leaving modulo
        self.membrane_potentials =  (membrane_potentials - spk*self.membrane_threshold)
        self.pre_spike_membrane_potentials = membrane_potentials * spk + self.pre_spike_membrane_potentials * (1 - spk)
        with torch.no_grad():
            
            # >> Set refractory period
            if self.apply_refrac:
                if self.refrac_dropout > 0:
                    refrac_add = torch.where(torch.rand_like(spk) < self.refrac_dropout, torch.zeros_like(spk), spk)
                else:
                    refrac_add = spk
                self.is_refrac.add_(refrac_add.bool())
        self.spike_log = spk[0].clone()
        self.mem_logs = check_membrane_quant[0].clone()
        self.pre_mem_logs = check_membrane[0].clone()

        return spk
    
    
    
