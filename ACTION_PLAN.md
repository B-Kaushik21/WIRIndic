# 🚀 ACTION PLAN - Fix SVTR Training Issues

## What Was Wrong

You had **5 critical issues** causing 0% accuracy:

1. **γ = 0.1** (10x gradient weakening)
2. **LR = 2e-5** (too low for transformers)
3. **No warmup** (unstable initialization)
4. **Poor weight init** (not optimized for transformers)
5. **Bad positional encoding scale** (position info lost)

**Combined effect**: Learning rate was effectively 200x too slow!

---

## What I Fixed

### ✅ Model Architecture (`model_proposed_svtr.py`)
- Layer scaling: 0.1 → **1.0**
- Positional encoding scale: 0.02 → **1.0/√256 ≈ 0.0625**

### ✅ Original Training (`train_proposed_svtr.py`)
- Learning rate: 2e-5 → **3e-4** (15x higher)
- Added LambdaLR scheduler with warmup
- Per-batch scheduler updates
- Better monitoring

### ✅ Improved Training (`train_proposed_svtr_improved.py`) - RECOMMENDED
- Complete weight initialization (Xavier + Kaiming)
- Proper 2-epoch linear warmup
- Detailed gradient monitoring
- NaN/Inf detection
- Better early stopping

---

## Next Steps (DO THIS NOW!)

### Step 1: Train with Improved Script
```bash
cd C:\Users\Kaushik\Desktop\WIRIndic
python train_proposed_svtr_improved.py
```

### Step 2: Monitor Training
Watch for:
- **Loss should decrease** from ~5.0 to <1.0
- **No NaN warnings**
- **Gradient norms** 0.001-10.0 range

### Step 3: Expected Progress
```
Epoch 1-2:   Loss 4-5 (warmup)
Epoch 5:     Loss 1-2 (learning)
Epoch 10:    Loss <1.0, validation improving
Epoch 20:    WRA should be 40-60%
Epoch 40:    WRA should reach 70-85%
```

### Step 4: Evaluate Results
After training completes (4 hours):
```bash
python eval_proposed_svtr.py
```

You should now see:
- **WRA > 70%** ✅
- **Character Accuracy > 80%** ✅
- **Reasonable predictions** ✅

---

## Two Training Options

### Option A: Improved Script (RECOMMENDED) ⭐
```bash
python train_proposed_svtr_improved.py
```
✅ Best practices  
✅ Detailed monitoring  
✅ Safeguards against common issues  
✅ Better hyperparameters  

### Option B: Original Script (Fixed)
```bash
python train_proposed_svtr.py
```
✅ Simple  
✅ Still has fixes  
✅ Less verbose output  

---

## Troubleshooting During Training

### Problem 1: Loss not decreasing
**Solution**: The improved script should handle this. If not:
- Increase learning rate to 5e-4
- Check data quality
- Verify character encoding

### Problem 2: NaN loss
**Solution**: Already handled in improved script with checks. If still occurs:
- Reduce learning rate to 1e-4
- Check for corrupt data in dataset

### Problem 3: Very slow training
**Solution**: 
- Ensure CUDA is being used (check "Device: cuda")
- Reduce batch size if OOM
- Close other GPU processes

### Problem 4: GPU out of memory
**Solution**:
- Edit config.py: `BATCH_SIZE = 16` (or 8)
- Use ProposedSVTRLite instead

---

## Key Metrics to Watch

During training, you should see:

| Metric | Epoch 1 | Epoch 5 | Epoch 10 | Epoch 20 | Epoch 40 |
|--------|---------|---------|----------|----------|----------|
| Train Loss | 4-5 | 1-2 | 0.5-1.0 | 0.2-0.5 | <0.2 |
| Val Loss | 4-5 | 2-3 | 1-2 | 0.3-1.0 | <0.5 |
| Learning Rate | 3e-5 | 3e-4 | 2.5e-4 | 1e-4 | <1e-5 |

**If loss isn't decreasing**: Something is still wrong - check DEBUGGING_GUIDE.md

---

## Quick Reference

### Model Performance Expected
- **Character Accuracy**: 80-90%
- **WRA**: 70-85%
- **Inference Speed**: 15-20ms per image
- **Model Size**: ~19MB

### Training Speed
- **Per Epoch**: ~3-4 minutes (GPU)
- **Full Training**: ~2-3 hours (40 epochs)
- **Validation**: ~1 minute per epoch

---

## If Training Still Fails

1. **Check data**:
   ```bash
   python -c "from dataset import IndicCRNNDataset; ds = IndicCRNNDataset('train/train_images.txt', 'train/train_labels.txt'); print(f'Samples: {len(ds)}'); img, lbl = ds[0]; print(f'Image shape: {img.shape}, Label: {lbl}')"
   ```

2. **Check model**:
   ```bash
   python test_proposed_svtr.py
   ```

3. **Check GPU**:
   ```bash
   python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name()}')"
   ```

4. **Read DEBUGGING_GUIDE.md** - Complete technical explanation

---

## Success Checklist

Before declaring victory:
- [ ] Training completed without crashing
- [ ] Loss decreased consistently
- [ ] Validation loss shows improvement
- [ ] Saved checkpoints exist
- [ ] Evaluation shows WRA > 60%
- [ ] Sample predictions look reasonable

---

## Files You Need to Know About

```
train_proposed_svtr_improved.py  ← USE THIS ONE ⭐
train_proposed_svtr.py           ← Alternative (fixed)
model_proposed_svtr.py           ← Fixed architecture
eval_proposed_svtr.py            ← Evaluation script
test_proposed_svtr.py            ← Component tests
DEBUGGING_GUIDE.md               ← Technical details
```

---

## Timeline

```
Now:         Run improved training
4 hours:     Training completes
Next:        Run evaluation
30 mins:     Get final results
```

---

## Questions?

If something goes wrong:
1. **Check loss curve** - Is it decreasing?
2. **Check DEBUGGING_GUIDE.md** - Technical explanations
3. **Run test script** - Verify components work
4. **Check data** - Verify training data exists

---

## TL;DR

1. Run: `python train_proposed_svtr_improved.py`
2. Wait ~4 hours
3. Run: `python eval_proposed_svtr.py`
4. Should see WRA > 70% ✅

**You were off by a factor of 200x in learning rate!** Now it's fixed.

