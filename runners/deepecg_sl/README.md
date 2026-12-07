# DeepECG-SL (EfficientNetV2, 77 classes)

| | |
|---|---|
| Weights | Hugging Face `heartwise/EfficientNetV2_77_Classes` @ `82274f2e6da2414ab37f209fd9bbb8d480f9543a`, file `efficientnet_deepecg_unscaled.pt` (SHA-256 checked before loading) |
| Licence | Apache-2.0 (model card) |
| Input | the released 12 x 2500 waveform (mV, 250 Hz), multiplied by 1/0.0048; no other preprocessing |
| Output | sigmoid probability for each of the 77 classes, named `dx:<class>` (no `heads.csv` needed) |
| Hardware | one GPU (about 1 GB); CPU works with `--model-arg device=cpu` |
| Environment | `requirements.txt` (torch 2.6.0, the version of the published run) |

```bash
pip install -r runners/deepecg_sl/requirements.txt
deepecg-bench run --model runners.deepecg_sl.adapter:DeepECGSL --data /path/to/deepecg-bench --out runs/deepecg_sl
deepecg-bench collect --out runs/deepecg_sl --data /path/to/deepecg-bench
```

## Checks against the published run

| check | input | result |
|---|---|---|
| fidelity | released float32 arrays (server) | largest difference per value 9.1e-4 (mean 7.6e-8); per-class AUROC equal at 2 decimals for 73 of 73 classes |
| public | PhysioNet WFDB records through `deepecg-bench run` | largest difference per value 0.053 (mean 7.3e-5); per-class AUROC equal at 2 decimals for 73 of 73 classes |

The WFDB records store values rounded to 1 µV; the model's input scaling makes a few borderline outputs move. The
published run used other batch compositions, which changes values at the 1e-4 level on GPUs (TF32).
