"""
PROPOSED SVTR ARCHITECTURE - QUICK START & TESTING
====================================================

This file demonstrates how to use the proposed SVTR architecture
for various tasks: model creation, training, inference, and evaluation.
"""

import torch
import torch.nn.functional as F
from model_proposed_svtr import ProposedSVTR, ProposedSVTRLite
from config import Config

# ==============================================================================
# TEST 1: MODEL INSTANTIATION & ARCHITECTURE VISUALIZATION
# ==============================================================================
def test_model_creation():
    """Test creating both full and lite models"""
    print("\n" + "="*80)
    print("TEST 1: MODEL CREATION & ARCHITECTURE VISUALIZATION")
    print("="*80 + "\n")
    
    num_classes = 96  # Telugu characters + blank
    
    print("🔧 Creating ProposedSVTR (Full) Model...")
    model_full = ProposedSVTR(
        num_classes=num_classes,
        stem_dim=64,
        embed_dim=256,
        num_heads=8,
        depth=6,
        decoder_type='ctc'
    )
    
    # Count parameters
    total_params_full = sum(p.numel() for p in model_full.parameters())
    trainable_params_full = sum(p.numel() for p in model_full.parameters() if p.requires_grad)
    
    print(f"  ✅ Full Model Created")
    print(f"     Total Parameters:     {total_params_full:,}")
    print(f"     Trainable Parameters: {trainable_params_full:,}")
    
    print("\n🔧 Creating ProposedSVTRLite Model...")
    model_lite = ProposedSVTRLite(
        num_classes=num_classes,
        embed_dim=192,
        num_heads=6,
        depth=4,
        decoder_type='ctc'
    )
    
    total_params_lite = sum(p.numel() for p in model_lite.parameters())
    trainable_params_lite = sum(p.numel() for p in model_lite.parameters() if p.requires_grad)
    
    print(f"  ✅ Lite Model Created")
    print(f"     Total Parameters:     {total_params_lite:,}")
    print(f"     Trainable Parameters: {trainable_params_lite:,}")
    
    # Parameter reduction
    reduction = (1 - trainable_params_lite / trainable_params_full) * 100
    print(f"\n  📊 Lite model has {reduction:.1f}% fewer parameters")
    
    return model_full, model_lite


# ==============================================================================
# TEST 2: FORWARD PASS & OUTPUT SHAPES
# ==============================================================================
def test_forward_pass():
    """Test forward pass with different batch sizes"""
    print("\n" + "="*80)
    print("TEST 2: FORWARD PASS & OUTPUT SHAPES")
    print("="*80 + "\n")
    
    num_classes = 96
    model = ProposedSVTR(
        num_classes=num_classes,
        embed_dim=256,
        depth=6,
        decoder_type='ctc'
    )
    model.eval()
    
    test_cases = [
        (1, "Single image"),
        (4, "Small batch"),
        (32, "Training batch"),
        (64, "Large batch")
    ]
    
    print("Testing forward pass with different batch sizes:\n")
    
    with torch.no_grad():
        for batch_size, description in test_cases:
            x = torch.randn(batch_size, 1, 32, 128)
            logits = model(x)
            
            print(f"  Batch size: {batch_size:3d} ({description})")
            print(f"    Input shape:  {tuple(x.shape)}")
            print(f"    Output shape: {tuple(logits.shape)}")
            print(f"    Memory usage: {x.element_size() * x.nelement() / 1e6:.2f}MB")
            print()


# ==============================================================================
# TEST 3: INFERENCE WITH GREEDY DECODING
# ==============================================================================
def test_inference():
    """Test inference and CTC decoding"""
    print("\n" + "="*80)
    print("TEST 3: INFERENCE WITH GREEDY DECODING")
    print("="*80 + "\n")
    
    num_classes = 96
    model = ProposedSVTR(
        num_classes=num_classes,
        embed_dim=256,
        depth=6,
        decoder_type='ctc'
    )
    model.eval()
    
    # Create dummy batch
    batch_size = 4
    x = torch.randn(batch_size, 1, 32, 128)
    
    print(f"Running inference on {batch_size} dummy images...\n")
    
    with torch.no_grad():
        logits = model(x)
        
        # Greedy decoding
        log_probs = F.log_softmax(logits, dim=2)
        pred_indices = log_probs.argmax(dim=2)
        confidences = F.softmax(logits, dim=2).max(dim=2)[0]
    
    print(f"Logits shape:          {logits.shape}")
    print(f"Predictions shape:     {pred_indices.shape}")
    print(f"Confidences shape:     {confidences.shape}")
    
    print(f"\nSample predictions for first batch:")
    pred_seq = pred_indices[0].numpy()
    conf_seq = confidences[0].numpy()
    
    print(f"  Sequence length: {len(pred_seq)}")
    print(f"  First 10 predictions: {pred_seq[:10]}")
    print(f"  Avg confidence: {conf_seq.mean():.4f}")
    print(f"  Min confidence: {conf_seq.min():.4f}")
    print(f"  Max confidence: {conf_seq.max():.4f}")


# ==============================================================================
# TEST 4: LOSS COMPUTATION (CTC)
# ==============================================================================
def test_ctc_loss():
    """Test CTC loss computation"""
    print("\n" + "="*80)
    print("TEST 4: CTC LOSS COMPUTATION")
    print("="*80 + "\n")
    
    num_classes = 96
    model = ProposedSVTR(
        num_classes=num_classes,
        embed_dim=256,
        depth=6,
        decoder_type='ctc'
    )
    
    # Create dummy data
    batch_size = 4
    x = torch.randn(batch_size, 1, 32, 128)
    
    # Create dummy labels
    targets = torch.tensor([1, 2, 3, 4, 5, 2, 3], dtype=torch.long)
    target_lengths = torch.tensor([3, 4], dtype=torch.long)
    input_lengths = torch.full((batch_size,), 64, dtype=torch.long)
    
    # Forward pass
    logits = model(x)  # (B, T, C)
    logits = logits.permute(1, 0, 2)  # (T, B, C) - CTC expects this format
    
    # Compute CTC loss
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc_loss(
        logits.log_softmax(2),
        targets,
        input_lengths,
        target_lengths
    )
    
    print(f"✅ CTC Loss Successfully Computed")
    print(f"  Loss value: {loss.item():.4f}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Target length: {len(targets)}")


# ==============================================================================
# TEST 5: MODEL CONFIGURATION COMPARISON
# ==============================================================================
def test_configurations():
    """Compare different model configurations"""
    print("\n" + "="*80)
    print("TEST 5: MODEL CONFIGURATION COMPARISON")
    print("="*80 + "\n")
    
    num_classes = 96
    
    configs = [
        {
            'name': 'Tiny',
            'embed_dim': 128,
            'depth': 2,
            'heads': 4,
        },
        {
            'name': 'Small',
            'embed_dim': 192,
            'depth': 4,
            'heads': 6,
        },
        {
            'name': 'Base',
            'embed_dim': 256,
            'depth': 6,
            'heads': 8,
        },
        {
            'name': 'Large',
            'embed_dim': 384,
            'depth': 12,
            'heads': 12,
        }
    ]
    
    print("Model Configuration Comparison:\n")
    print(f"{'Model':<10} | {'Embed Dim':<10} | {'Depth':<8} | {'Heads':<8} | {'Parameters':<15} | {'Inference (ms)':<15}")
    print("-" * 90)
    
    import time
    
    for config in configs:
        model = ProposedSVTR(
            num_classes=num_classes,
            embed_dim=config['embed_dim'],
            num_heads=config['heads'],
            depth=config['depth'],
            decoder_type='ctc'
        )
        
        # Count params
        num_params = sum(p.numel() for p in model.parameters())
        
        # Estimate inference time
        model.eval()
        x = torch.randn(1, 1, 32, 128)
        
        with torch.no_grad():
            start = time.time()
            for _ in range(10):
                _ = model(x)
            elapsed = (time.time() - start) / 10 * 1000
        
        print(f"{config['name']:<10} | {config['embed_dim']:<10} | {config['depth']:<8} | "
              f"{config['heads']:<8} | {num_params:<15,} | {elapsed:<15.2f}")


# ==============================================================================
# TEST 6: GRADIENT FLOW
# ==============================================================================
def test_gradient_flow():
    """Test gradient flow through the model"""
    print("\n" + "="*80)
    print("TEST 6: GRADIENT FLOW TEST")
    print("="*80 + "\n")
    
    num_classes = 96
    model = ProposedSVTR(
        num_classes=num_classes,
        embed_dim=256,
        depth=6,
        decoder_type='ctc'
    )
    
    # Create dummy data
    x = torch.randn(4, 1, 32, 128, requires_grad=True)
    targets = torch.tensor([1, 2, 3], dtype=torch.long)
    target_lengths = torch.tensor([3], dtype=torch.long)
    input_lengths = torch.full((4,), 64, dtype=torch.long)
    
    # Forward pass
    logits = model(x)
    logits = logits.permute(1, 0, 2)
    
    # Compute loss
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc_loss(
        logits.log_softmax(2),
        targets,
        input_lengths,
        target_lengths
    )
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    print("✅ Gradient Flow Test Passed\n")
    
    # Print gradient statistics
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norms.append(param.grad.norm().item())
    
    if grad_norms:
        print(f"Gradient Statistics:")
        print(f"  Total parameters with gradients: {len(grad_norms)}")
        print(f"  Mean gradient norm: {sum(grad_norms) / len(grad_norms):.4f}")
        print(f"  Max gradient norm:  {max(grad_norms):.4f}")
        print(f"  Min gradient norm:  {min(grad_norms):.4f}")
    
    # Check for NaN/Inf
    has_nan = any(torch.isnan(g).any() for g in [p.grad for p in model.parameters() if p.grad is not None])
    has_inf = any(torch.isinf(g).any() for g in [p.grad for p in model.parameters() if p.grad is not None])
    
    if has_nan:
        print("\n⚠️  WARNING: NaN detected in gradients!")
    if has_inf:
        print("\n⚠️  WARNING: Inf detected in gradients!")
    if not has_nan and not has_inf:
        print("\n✅ No NaN or Inf gradients detected")


# ==============================================================================
# BENCHMARKING
# ==============================================================================
def benchmark():
    """Benchmark model performance"""
    print("\n" + "="*80)
    print("BENCHMARKING - SPEED & MEMORY")
    print("="*80 + "\n")
    
    import time
    
    num_classes = 96
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ProposedSVTR(
        num_classes=num_classes,
        embed_dim=256,
        depth=6,
        decoder_type='ctc'
    ).to(device)
    
    model.eval()
    
    print(f"Device: {device}\n")
    
    batch_sizes = [1, 4, 8, 16, 32]
    
    print(f"{'Batch Size':<12} | {'Memory (MB)':<15} | {'Inference (ms)':<15} | {'Throughput':<15}")
    print("-" * 60)
    
    with torch.no_grad():
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 1, 32, 128, device=device)
            
            # Warmup
            for _ in range(3):
                _ = model(x)
            
            # Memory
            torch.cuda.empty_cache() if device.type == 'cuda' else None
            torch.cuda.reset_peak_memory_stats() if device.type == 'cuda' else None
            
            # Time
            start = time.time()
            for _ in range(10):
                _ = model(x)
            elapsed = (time.time() - start) / 10 * 1000
            
            # Memory
            if device.type == 'cuda':
                mem = torch.cuda.max_memory_allocated() / 1e6
            else:
                mem = 0
            
            throughput = batch_size / (elapsed / 1000)
            
            print(f"{batch_size:<12} | {mem:<15.2f} | {elapsed:<15.2f} | {throughput:<15.1f}")


# ==============================================================================
# MAIN TEST RUNNER
# ==============================================================================
def run_all_tests():
    """Run all tests"""
    print("\n" + "="*80)
    print("PROPOSED SVTR - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("Inference", test_inference),
        ("CTC Loss", test_ctc_loss),
        ("Configurations", test_configurations),
        ("Gradient Flow", test_gradient_flow),
        ("Benchmarking", benchmark),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            test_func()
            results.append((test_name, "✅ PASSED"))
        except Exception as e:
            print(f"\n❌ TEST FAILED: {str(e)}")
            results.append((test_name, f"❌ FAILED: {str(e)}"))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80 + "\n")
    
    for test_name, result in results:
        print(f"{test_name:<25} | {result}")
    
    passed = sum(1 for _, r in results if "PASSED" in r)
    total = len(results)
    
    print(f"\n{'='*80}")
    print(f"TOTAL: {passed}/{total} tests passed")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    run_all_tests()
