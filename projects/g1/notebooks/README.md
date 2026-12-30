# Hosted GPU notebook

Ready-to-run pilot notebook: [G1_Colab.ipynb](./G1_Colab.ipynb).

Open it in Google Colab from the private GitHub repository. If Colab cannot access the private repository directly, download the notebook file from GitHub and upload it through Colab's File → Upload notebook.

Before running:
1. In Colab, select Runtime → Change runtime type → GPU (T4 if available).
2. Run all cells from top to bottom.
3. The notebook uses standard PEFT LoRA with non-quantized BF16/FP16 model loading. It does not require bitsandbytes.
4. It trains only on the synthetic bilingual seed set committed in this project.
5. It compares the parent model and adapter using the exact same immutable base-model revision.
6. It mounts Google Drive and writes the adapter, paired evaluation outputs, and lineage metadata to `MyDrive/G1_Runtime/g1_output/`. It also offers `G1_adapter_candidate.zip` as an optional download. The manifest includes training-data and held-out-data hashes, evaluation-output hash, and per-file adapter SHA-256 hashes.

The G1 Actions workflow validates JSON notebook structure, parses each Python code cell, checks the non-quantized LoRA contract, and runs the artifact-bound promotion tests. This does not execute the GPU training notebook.

After training, open [G1_Runtime_Paired_Evaluation.ipynb](../../runtime/G1_Runtime_Paired_Evaluation.ipynb) to compare Base / Adapter / Adapter + Experience using the persisted Drive files. The Runtime Quickstart uses the same Drive layout. The free GPU runtime is best-effort; availability and session duration are controlled by Google. This notebook does not upload anything to Hugging Face or modify the GitHub repository. Keep the Drive folder and optional downloaded artifact private.

The initial seed set (16 train / 12 evaluation examples) is only a pipeline smoke-test. It is not enough to claim meaningful individualization. Do not promote the adapter until a larger reviewed dataset and human evaluation are complete.
