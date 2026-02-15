# Google Colab Training Instructions - UPDATED

## Quick Start (Copy-Paste into Colab)

### Step 1: Install Dependencies

```python
# Use Colab's built-in packages + minimal additions
!pip install -q --upgrade transformers peft trl accelerate
!pip install -q datasets==2.16.1
!pip install -q --upgrade bitsandbytes
!pip install -q scikit-learn matplotlib seaborn scipy
```

### Step 2: Upload train.py

Upload the updated `train.py` file from `training/train.py` to Colab, then run:

```python
!python train.py
```

### Step 3: Download the Model

After training completes (30-60 minutes), download all files:

```python
# Zip the model folder
!zip -r model_output.zip /content/model_output

# Download
from google.colab import files
files.download('model_output.zip')
```

### Step 4: Extract Locally

1. Unzip `model_output.zip`
2. Copy ALL files to `financial_llm/backend/model_output/`

Required files:
- ✅ config.json (NOW INCLUDED!)
- ✅ adapter_config.json
- ✅ adapter_model.safetensors
- ✅ tokenizer.json
- ✅ tokenizer_config.json

## What Was Fixed

### 1. Config.json Now Saved Explicitly
The training script now:
- Saves model.config explicitly
- Verifies config.json exists
- Creates it manually if missing
- Ensures `num_labels=3` is set correctly

### 2. All Components Fixed
- ✅ Dataset loading (datasets==2.16.1)
- ✅ eval_strategy (instead of deprecated evaluation_strategy)
- ✅ Tokenizer parameter (removed from Trainer)
- ✅ Padding token ID (set after model loads)
- ✅ Config saving (explicit save_pretrained)

## Expected Output

You should see:
```
✓ Config verified: /content/model_output/config.json
✓ Model saved to: /content/model_output
  Files saved:
    - config.json (with num_labels=3)
    - adapter_config.json (LoRA adapters)
    - adapter_model.safetensors
    - tokenizer files
```

## Troubleshooting

### If dataset fails to load:
The script uses `datasets==2.16.1` which supports dataset scripts. If you still get errors, that's expected with newer versions - we're already using the correct version.

### If model shows 2 classes instead of 3:
This was the bug! The new script explicitly saves config with `num_labels=3`.

### If Colab disconnects:
- Enable "Runtime → Runtime settings → Runtime shape: High RAM"
- Keep browser tab active
- Or use Kaggle instead

## After Training

Once you have the model locally:

```powershell
# In backend folder
Rename-Item model_output_backup model_output  # if you backed it up
# Or just extract the new files to model_output/

# Restart backend
python main.py
```

The model should now:
- ✅ Load correctly (no missing config)
- ✅ Have 3 output classes (not 2)
- ✅ Make accurate predictions
- ⚠️ Still run on CPU (due to 4GB VRAM limit)

For portfolio demos, **mock mode is still recommended** for instant predictions!
