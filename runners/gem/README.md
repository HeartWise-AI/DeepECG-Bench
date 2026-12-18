# GEM-7B (page image + signal)

| | |
|---|---|
| Weights | Hugging Face `LANSG/GEM` @ `69ae5d620e7bbca8c9c6e76d0f75ae160ac137fa`; ECG tower `cpt_wfep_epoch_20.pt` (ECG-CoCa, from the authors' Google Drive link in the GEM README; SHA-256 checked); the vision tower `openai/clip-vit-large-patch14-336` and the tower's text encoder `ncbi/MedCPT-Query-Encoder` are downloaded by GEM's code without a pinned revision (the published run used MedCPT @d83a36cc) |
| Code | github.com/lanxiang1017/GEM @ `c8a580faae819c57c008e94fa080f5d3c6881769` (Apache-2.0), installed from a clone (see below) |
| Input | the ECG page (`pages/` of the dataset folder) through GEM's `process_images` with the released `image_aspect_ratio: "ori"` (shortest side 336, then a 336 x 336 centre crop: the model sees the middle of the page); the signal resampled to 500 Hz (`resample_poly(x, 2, 1)`), leads in GEM's training order (I, II, III, aVR, aVF, aVL, V1-V6) |
| Decoding | fp16, greedy, 1 beam, at most 1,024 new tokens, one question per call, prompt template `llava_v1` |
| Environment | `requirements.lock` (the environment of the published run: torch 2.1.2, transformers 4.37.2, timm 0.6.13) |

```bash
git clone https://github.com/lanxiang1017/GEM && git -C GEM checkout c8a580faae819c57c008e94fa080f5d3c6881769
pip install -r runners/gem/requirements.lock
pip install -e GEM          # editable: a normal install leaves out the tower's model configuration files
pip install -e ".[run]"
deepecg-bench run --model runners.gem.adapter:GEM --model-arg ecg_tower=/path/to/cpt_wfep_epoch_20.pt \
    --data /path/to/deepecg-bench --out runs/gem_7b [--ids questions.csv]
deepecg-bench collect --out runs/gem_7b --data /path/to/deepecg-bench
```

About 4 to 6 s per question on one GPU (fp16, 15 GB of GPU memory).

## Checks against the published run

On 199 questions of the generative set (stratified by question category):

| check | input | result |
|---|---|---|
| fidelity | released float32 arrays + the pages behind the published run (server) | identical answers for 199 of 199 questions |
| public | PhysioNet WFDB records + pages drawn by `deepecg-bench render` | identical answers for 113 of 199 questions; ROUGE-L between the new and the published answer: median 1.00 (interquartile range 0.77-1.00); where both answers start with yes or no, the same for 30 of 30 |

The pages drawn from the released waveforms show the traces at a slightly different height (one amplitude factor per
ECG, see `deepecg-bench render`), and the released waveforms are rounded to 1 uV. Greedy decoding turns these small
input changes into different wording for 86 of the 199 answers. Where an answer starts with yes or no in both runs (30
answers), it is the same; the other answers were not compared for meaning (the judge does that, see `deepecg-bench judge`).

## Questions about several ECGs

`answer_multi` answers the longitudinal questions (`deepecg-bench longitudinal pages` writes the run file and the
stamped images; then `deepecg-bench run --questions RUN.parquet --images IMAGES`). On 32 questions of the 660-item
longitudinal subset (8 per question type; sequences with 2, 3 and 4 ECGs; conditions A to D; separate images), with the
inputs of the published longitudinal run (the question's stamped images and the released float32 arrays, on the server),
the answers are identical to the published longitudinal answers for 32 of 32 questions.
