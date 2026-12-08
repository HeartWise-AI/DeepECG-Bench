# ECGFounder (150-class head)

| | |
|---|---|
| Weights | Hugging Face `PKUDigitalHealth/ECGFounder` @ `d9b1793951b2342f5f7e84f1ac03cd37f8a08724`, file `12_lead_ECGFounder.pth` (SHA-256 checked) |
| Code | `vendor/net1d.py`, `vendor/tasks.txt` and `filter_bandpass` (`vendor/filtering.py`) from github.com/PKUDigitalHealth/ECGFounder @ 04edac702b61, unchanged, MIT (`vendor/LICENSE`) |
| Licence | MIT (code and weights) |
| Input | the released waveform (250 Hz, mV) linearly interpolated to 5,000 samples, `filter_bandpass` at 500 Hz, one z-score over the 12 x 5,000 array (the repository's README asks for its dataset.py preprocessing) |
| Output | sigmoid probabilities for the model's 150 labels (`vendor/tasks.txt`) |
| Heads | `heads.csv`: 28 exact and 18 close matches to the 77 classes (reviewed before scoring); only exact matches were used for the published results |
| Environment | `requirements.txt` (the versions of the published run) |

```bash
pip install -r runners/ecgfounder/requirements.txt
deepecg-bench run --model runners.ecgfounder.adapter:ECGFounder --data /path/to/deepecg-bench --out runs/ecgfounder
deepecg-bench collect --out runs/ecgfounder --data /path/to/deepecg-bench --heads runners/ecgfounder/heads.csv
```

## Checks against the published run

| check | input | result |
|---|---|---|
| fidelity | released float32 arrays, published order and batches (server) | identical outputs (largest difference 0 over 3.75 million values) |
| public | PhysioNet WFDB records through `deepecg-bench run` | largest difference per value 0.070 (mean 1.2e-4); per-class AUROC of the mapped exact heads equal at 2 decimals for 27 of 27 eligible classes |

The WFDB records store values rounded to 1 µV; filtering and the z-score spread that rounding into small output changes.
