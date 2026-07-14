# DECAST 

This folder contains the implementation of DECAST used by the
Space Weather manuscript. It is meant for the paper supplement 

- `decast_model.py`: full DECAST network, with climatology-anomaly inputs,
  local-solar-time channels, FiLM driver injection, storm-driver AdaLN, the
  factorized spatiotemporal encoder, and the horizon cross-attention decoder.
- `data.py`: CODE final IONEX and OMNI data pipeline, F10.7-scaled climatology,
  anomaly standardization, and train/validation DataLoaders.
- `train_decast.py`: base-model training script with the paper hyperparameters.

The folder intentionally excludes comparison baselines, ablations, empirical
reference models, test-set reporting, plotting, statistical tests, and synthetic
data utilities.

## Usage

Prepare an OMNI CSV with these columns:

```text
datetime,Dst,Kp,BzIMF,F107,vsw,Nsw
```

Place CODE final IONEX files under yearly directories, for example:

```text
/path/to/ionex/2003/codg0010.03i
/path/to/ionex/2003/codg0020.03i.gz
/path/to/ionex/2004/...
```

Train the base model:

```bash
python paper2/code/train_decast.py \
  --ionex-root /path/to/ionex \
  --omni-csv /path/to/omni_1998_2024.csv \
  --output-dir paper2/code/runs/decast
```

Defaults: train years 2003-2016, validation years
2017-2018, 12 input maps, 12 forecast maps, 2 hr cadence, batch size 16,
30 epochs, AdamW with learning rate 2e-4, weight decay 5e-5, 2000 warm-up
steps, cosine decay, gradient clipping at 1.0, mixed precision on CUDA, and
EMA decay 0.999.

The model predicts normalized anomaly maps. The raw TEC forecast is recovered as

```text
V_hat = inverse_normalize(A_hat) + target_climatology
```

For every sample, OMNI interpolation and gap filling are performed on a view
truncated at the forecast initialization epoch. Short internal gaps of up to 6 hr
are interpolated; remaining values are propagated only within the already
available history. The 81-day F10.7 value used to scale all target climatology
maps is likewise computed only from data available through initialization.

Training statistics and samples exclude the Halloween 2003, November 2004, and
St. Patrick's Day 2015 storm windows, each with the manuscript's 3-day buffer.

Checkpoints contain the model weights, model configuration, training arguments,
latitude-row normalizer, training climatology, and the F10.7 reference value.
