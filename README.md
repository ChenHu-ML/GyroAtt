This repository provides the **official PyTorch implementation** of our NeurIPS 2025 paper:

> **"GyroAtt: Towards a General Attention Framework on Gyrovector Spaces for Matrix Manifolds"**

## Project Structure

```text
gyroatt/
  functional.py
  GrassmannGyro.py
  SPDGyro.py
  GyroAttention.py
```

Training entry scripts:

- `expirement/bcicha.py`
- `expirement/mamem.py`
- `expirement/hydra_bcicha.py`
- `expirement/hydra_mamem.py`


## Dataset

Public dataset links:

1. BCIC-IV-2a: https://www.bbci.de/competition/iv/
2. MAMEM-SSVEP-II: https://www.mamem.eu/results/datasets/
3. BCI-ERN: https://www.kaggle.com/competitions/inria-bci-challenge/data

Optional historical data mirror from the original project:
https://drive.google.com/file/d/1_KBfSNzvxCZ-HwiOASQhlFe8wwsq4vHt/view?usp=sharing


## Citation

If you use this code, please cite:

```bibtex
@inproceedings{
wang2025towards,
title={Towards a General Attention Framework on Gyrovector Spaces for Matrix Manifolds},
author={Rui Wang and Chen Hu and Xiaoning Song and Xiaojun Wu and Nicu Sebe and Ziheng Chen},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=lovTDtbsdZ}
}
```
