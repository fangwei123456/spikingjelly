# Stateless attention-product increments

`ann2snn.operators.matmul_delta` and `mul_delta` compute the product-current
increment from two current cumulative values and two current input increments:

`dC = dA @ (B - dB) + A @ dB`, or the elementwise equivalent.

The caller owns the only authoritative cumulative input state. A spiking
attention block can decode those values from neuron counts and fixed physical
amplitudes. These functions hold no additional input mirrors or output state;
the block owns its synaptic current accumulator and request reset.

Each product contains an input increment. A block must verify actual spike codes
and amplitudes before claiming event-input coverage. Floating increments and the
returned current are not automatically spikes. Existing TD operators continue
to implement their published cumulative-evaluate-difference behavior.

All four inputs are FP32 on one device. Each cumulative operand and its increment
must have identical shapes. The two sides follow Torch matmul/elementwise
broadcasting, including noncontiguous views. No time axis is interpreted by these
functions. Conversion blocks invoke them once per SNN tick, without folding ticks
into a matrix batch. Nonfinite propagation and autograd follow Torch; the
conversion block enforces its finite-neuron and event-port invariants.

Validation covers simultaneous changes and the single cross term, first tick,
signed32 and unsigned32 event trajectories, broadcast gates, noncontiguous heads,
input immutability, dtype and pair-shape errors. GPU tests run with TF32 disabled.
FP32 incremental and direct-difference products can round differently; random
bounded inputs use rtol1e-5/atol1e-6, while dyadic event trajectories compare exactly.

This is an experimental numerical primitive for QK, AV, gates and later memory
updates. It does not add a model recipe or establish task quality, speed or energy.
