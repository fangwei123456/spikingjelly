spikingjelly.datasets.shd module
=====================================

.. _shd-frame-labels:

Migrating SHD and SSC frame checkpoints
----------------------------------------

Frame and event modes now use the same HDF5 labels before ``target_transform``.
Standard frame caches already store each sample under its original label.
Reuse them by constructing a new dataset. Each split must contain one directory
per class, named ``0`` through ``19`` for SHD or ``0`` through ``34`` for SSC.

Older frame datasets assigned output indices in lexicographic directory order
(``0``, ``1``, ``10``, ...). For example, output 2 represented HDF5 label 10.
An old checkpoint can load successfully and still give incorrect accuracy.
If it was trained with this ordering, reorder its scores along the class axis
before evaluation. For saved predictions or labels, convert the indices directly.

.. code-block:: python

    import torch

    num_classes = 20  # Use 35 for SSC.
    old_to_new = torch.tensor(sorted(range(num_classes), key=str))
    new_to_old = old_to_new.argsort()

    # Example scores with classes on the last axis.
    old_scores = torch.eye(num_classes)
    scores = old_scores.index_select(-1, new_to_old.to(old_scores.device))
    assert scores[2].argmax().item() == 10

    # Alternatively, convert saved indices.
    old_indices = torch.tensor([0, 1, 2])
    indices = old_to_new.to(old_indices.device)[old_indices]
    assert indices.tolist() == [0, 1, 10]

For tied scores, convert the original predicted indices to preserve the old
tie-breaking order. Skip conversion for event models and models already trained
with HDF5 labels. Remove any workaround that corrected the old dataset labels.

Custom frame integration
------------------------

For :class:`SpikingHeidelbergDigits <spikingjelly.datasets.shd.SpikingHeidelbergDigits>` and :class:`SpikingSpeechCommands <spikingjelly.datasets.shd.SpikingSpeechCommands>`, ``custom_integrate_function`` should have the following form:

.. code:: python

   import os
   import h5py
   import numpy as np
   from spikingjelly.datasets import utils


   def custom_integrate_function_example(h5_file: h5py.File, i: int, output_dir: str, W: int):
      events = {'t': h5_file['spikes']['times'][i], 'x': h5_file['spikes']['units'][i]}
      label = h5_file['labels'][i]
      frames = np.zeros([2, W])
      index_split = np.random.randint(low=0, high=len(events['t']))
      frames[0] = np.bincount(events['x'][:index_split].astype(int), minlength=W)
      frames[1] = np.bincount(events['x'][index_split:].astype(int), minlength=W)
      fname = os.path.join(output_dir, str(label), str(i))
      utils.np_savez(fname, frames=frames)

.. automodule:: spikingjelly.datasets.shd
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members:
