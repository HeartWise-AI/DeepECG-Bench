"""Question-answer generator that built the DeepECG-Bench question-answer pairs.

Provenance (logic unchanged; the only edits are relative imports, no ``sys.path`` changes, the MIMIC-IV metadata path
read from ``DEEPECG_BENCH_MIMIC_METADATA``, and the removal of two demonstration ``main()`` functions):

- ``build_full_test_qa.py``, ``ecg_answer_generator.py``, ``ecg_prompt_maker.py``, ``dataset_column_mappings.py``:
  HeartWise-AI/ECG_Dataset_QA, branch ``full-test-qa``, commit 77a0409.
- ``constants.py``: HeartWise-AI/ECG_tokenizer ``utils/constants.py``, commit 64f7963 (MIT License,
  Copyright (c) 2026 HeartWise.AI), unchanged.

SHA-256 of the source files before the edits::

    build_full_test_qa.py       c20540f5f31a80ee4cb3528206f7a020fbea436df3c4938e7a4e6ac37f7a8acc
    ecg_answer_generator.py     2086a42173b2ad4c6ca6dd90daad8a8d59689291c8ab028db3f8dc4e2486f969
    ecg_prompt_maker.py         f75db9342ca54f8ed3fb32b6b79fa38351195eb9dfd9cd50951c99c64263a96a
    dataset_column_mappings.py  8add81d822d2b83feb309a876cdb3486d2ff95f6f8c03711ab2795b04e90bdd2
    constants.py                9f67f840633c0436a480114deb366cfb35b2871d94f39258a1b2e5789bcea4ca
"""
