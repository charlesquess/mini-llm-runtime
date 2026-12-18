"""Only offsets and synthetic activations cross the process boundary."""
import subprocess
import sys
import tempfile
import gguf
import numpy as np
import torch
from torch.nn.functional import rms_norm

exe, path = sys.argv[1:]
reader = gguf.GGUFReader(path)
assert reader.fields['general.architecture'].contents() == 'qwen35'
assert abs(reader.fields['qwen35.attention.layer_norm_rms_epsilon'].contents()-1e-6) < 1e-12
tensors = {t.name: t for t in reader.tensors}
norm, key, kn = [tensors[f'blk.3.{name}.weight']
                 for name in ['attn_norm', 'attn_k', 'attn_k_norm']]
for tensor, shape, fmt in [(norm, [5120], 'F32'), (key, [5120, 1024], 'Q4_K'),
                           (kn, [256], 'F32')]:
    assert list(tensor.shape) == shape and tensor.tensor_type.name == fmt
    print(tensor.name, shape, fmt)
w = torch.from_numpy(gguf.dequantize(key.data, key.tensor_type).copy()).double()
scale, ks = [torch.from_numpy(t.data.copy()).double() for t in [norm, kn]]
torch.manual_seed(7)
for i in range(3):
    x = torch.randn(5120)
    y = w @ rms_norm(x.double(), (5120,), scale, 1e-6)
    ref = torch.cat((y, rms_norm(y.view(4, 256), (256,), ks, 1e-6).flatten()))
    with tempfile.NamedTemporaryFile() as f:
        f.write(x.numpy().tobytes())
        f.flush()
        out = subprocess.check_output([exe, path, str(norm.data_offset), str(key.data_offset),
                                       str(kn.data_offset), f.name])
    actual = np.frombuffer(out, dtype='<f4')
    np.testing.assert_allclose(actual, ref.numpy(), atol=1e-4, rtol=1e-5, equal_nan=False)
    print('case', i, 'max_abs', np.max(np.abs(actual-ref.numpy())))
