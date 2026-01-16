This is **Thinc**, but with the architectural stupidity  that **AUTOMATICALLY IMPORTS** packages not listed in `Requires` or `Required-by` — like `torch` **fixed**

This behavior causes issues where it **stalls for ~3 seconds loading CUDA** — **even if you don't need CUDA or Torch** e.g using spacy.

---

### Example

```python
Python 3.10.11 (tags/v3.10.11:7d4cc5a, Apr  5 2023, 00:38:17) [MSC v.1929 64 bit (AMD64)] on win32
Type "help", "copyright", "credits" or "license" for more information.
>>> import spacy
>>> import sys
>>> "torch" in sys.modules
True
>>> from thinc.api import get_current_ops
>>> print(get_current_ops().name)
numpy
```

**WTF? Why is `torch` even being imported?**

---

```python
try:  # pragma: no cover
    import torch
    import torch.utils.dlpack

    has_torch = True
    has_torch_cuda_gpu = torch.cuda.device_count() != 0
    has_torch_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_built()
    has_torch_mps_gpu = has_torch_mps and torch.backends.mps.is_available()
    has_torch_gpu = has_torch_cuda_gpu
    torch_version = Version(str(torch.__version__))
    has_torch_amp = (
        torch_version >= Version("1.9.0")
        and not torch.cuda.amp.common.amp_definitely_not_available()
    )
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    has_torch = False
    has_torch_cuda_gpu = False
    has_torch_gpu = False
    has_torch_mps = False
    has_torch_mps_gpu = False
    has_torch_amp = False
    torch_version = Version("0.0.0")
```

---

**This is exactly why. Why would you do this?**
