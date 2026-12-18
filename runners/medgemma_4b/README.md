# MedGemma-4B-it (page image)

| | |
|---|---|
| Weights | Hugging Face `google/medgemma-4b-it` @ `290cda5eeccbee130f987c4ad74a59ae6f196408` (gated: accept the Health AI Developer Foundations terms on the model page, then `huggingface-cli login`) |
| Input | the ECG page (`pages/` of the dataset folder, 1,250 x 625), RGBA put on white; the processor's chat template with the system message "You are an expert cardiologist." and a user turn with the question text, then the image |
| Decoding | bfloat16, greedy, at most 1,024 new tokens, one question per call; about 16 s per question on one GPU |
| Environment | `requirements.lock` (the environment of the published run: torch 2.6.0 for CUDA 12.4, transformers 5.5.0) |

```bash
pip install -r runners/medgemma_4b/requirements.lock
pip install -e ".[run]"
deepecg-bench run --model runners.medgemma_4b.adapter:MedGemma4B --data /path/to/deepecg-bench \
    --out runs/medgemma_4b_image [--ids questions.csv]
deepecg-bench collect --out runs/medgemma_4b_image --data /path/to/deepecg-bench
```

## Checks against the published run

On 199 questions of the generative set (stratified by question category):

| check | input | result |
|---|---|---|
| fidelity | the pages behind the published run (server); the dataset folder's `pages/` holds these pages with the same pixels | identical answers for 199 of 199 questions |
| public | pages drawn by `deepecg-bench render` from the PhysioNet WFDB records | identical answers for 11 of 199 questions; ROUGE-L between the new and the published answer: median 0.58 (interquartile range 0.42-0.80) |

MedGemma-4B reads only the page image, and the pages drawn from the released waveforms show the traces at a slightly
different height (one amplitude factor per ECG, see `deepecg-bench render`). Its long free-text answers (median about
1,800 characters) change wording on almost every question. Whether the conclusions change was not measured here (that
needs the judge on the new answers: `deepecg-bench judge fill` and `judge score`). Results of this runner on drawn pages
are therefore not expected to equal the published MedGemma-4B results; they are a run of the same model on public
inputs. With the pages of the dataset folder (the default), the runner gets the same page pixels as in the fidelity
check (not run again on them here).

## Questions about several ECGs

`answer_multi` answers the longitudinal questions (`deepecg-bench longitudinal pages` writes the run file and the
stamped images; then `deepecg-bench run --questions RUN.parquet --images IMAGES`). On 32 questions of the 660-item
longitudinal subset (8 per question type; sequences with 2, 3 and 4 ECGs; conditions A to D; separate images), with the
inputs of the published longitudinal run (the question's stamped images, on the server), the answers are identical to
the published longitudinal answers for 32 of 32 questions.
