# rnnoise-python

Python bindings for RNNoise.

## Local build

```powershell
git submodule update --init --recursive
python tools/prepare_rnnoise_source_tree.py
python -m pip wheel . -w dist
```
