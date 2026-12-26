# FCP pretraining

Follow the [setup and launch commands](../README.md#train) in the project README.
Use the same absolute work directory throughout. The FCP data pipeline and trainer
run independently of the baseline repositories. Build the container and install
packages on the CPU architecture you will use for training. If FlashAttention needs to compile, you can restrict it
to the target GPU architecture, for example `FLASH_ATTN_CUDA_ARCHS=90 bash install_train.sh`
on GH200.

## Data preparation

`train/preprocessing.py` downloads the FCP triples and FineWeb-Edu source documents,
restores document boundaries, and packs the reconstruction examples. It needs
network access during the download stage. To separate downloading from packing,
run the following after installing the training dependencies.

```bash
DATA="$FCP_WORK_DIR/data"
bash run.sh train/preprocessing.py --output-dir "$DATA" --stage download
bash run.sh train/preprocessing.py --output-dir "$DATA" --stage prepare --shards 0 --limit 64
bash run.sh train/preprocessing.py --output-dir "$DATA" --stage prepare --workers 4
bash run.sh train/preprocessing.py --output-dir "$DATA" --stage finalize
```

The pilot uses shard 0 and stops at a document boundary. The row limit controls
packing and still requires the complete first source shard. Full preprocessing
validates every shard before writing `$DATA/fcp/READY.json`. Adjust `--workers`
to the CPU and memory available for packing.

## Pretraining

[The FCP trainer](fcp_backend.py) initializes the model from its local architecture.
It resets positions at each fragment and trains only on unmasked reconstruction
targets. Each update averages the loss over all target tokens across GPUs.

`train/train.py` uses four GPUs, BF16, and FlashAttention 2. The default global
batch contains 128 packs. Check the configuration before allocating four GPUs.

```bash
bash run.sh train/train.py --check-imports \
    --data-dir "$DATA" --checkpoint-root "$FCP_WORK_DIR/checkpoints"
```

Run the two [checkpoint tests](../README.md#train) in order. They use
`$DATA/pilot/fcp/000` and store recovery state under `$DATA/smoke/fcp`.
Full pretraining checks this state and the complete corpus before it starts.
Use fresh data and checkpoint directories when switching from the previous
trainer. The saved code fingerprints must match for a resume.
