# Lab 3.4: Model Match-Up

## Introduction

Welcome to Lab 3.4 - the capstone of Unit 3! You'll rigorously compare BERT vs DistilBERT on real IMDB data, measuring not just accuracy but F1, precision, recall, inference speed, and bias. This is how production model selection actually works.

**The Big Idea:** Model selection requires balancing accuracy, speed, cost, and fairness - not just picking the highest benchmark score.

---

## Learning Objectives

- Apply nuanced metrics (Precision, Recall, F1) beyond accuracy
- Measure operational costs (latency vs throughput)
- Understand knowledge distillation trade-offs (BERT → DistilBERT)
- Assess model bias through counterfactual testing
- Make data-driven production decisions

---

## Key Concepts

### Why Accuracy Fails

**Example: NER Task**
- 95% of tokens are "O" (outside entity)
- Model predicting all "O" → 95% accuracy, 0% utility
- **Solution:** Use F1, precision, recall

**Example: Spam Detection**
- 99% legitimate emails, 1% spam
- Model predicting all "not spam" → 99% accuracy, useless
- **Solution:** Precision (don't delete real emails), Recall (catch spam)

### The Three Key Metrics

**Precision:** Of predictions, how many correct?
- Formula: `TP / (TP + FP)`
- High precision critical: Spam filters, medical diagnosis
- Question: "Of emails I marked spam, how many were actually spam?"

**Recall:** Of true cases, how many found?
- Formula: `TP / (TP + FN)`
- High recall critical: Legal discovery, medical screening
- Question: "Of all spam emails, how many did I catch?"

**F1-Score:** Harmonic mean of Precision and Recall
- Formula: `2 × (P × R) / (P + R)`
- Standard NLP metric for balanced evaluation
- Punishes extreme imbalance (P=100%, R=10% → F1=18%)

### Latency vs Throughput

**Latency:** Time for ONE prediction (ms)
- Critical for: Chatbots, autocomplete, real-time systems
- User won't wait >2 seconds

**Throughput:** Predictions PER SECOND
- Critical for: Batch processing, offline analysis
- Process 1TB emails overnight

### BERT vs DistilBERT

**BERT-base:**
- 12 layers, 110M parameters, ~440MB
- Latency: ~50ms (CPU), ~5ms (GPU)
- Accuracy: 92-95% on sentiment

**DistilBERT:**
- 6 layers, 66M parameters, ~250MB
- Latency: ~20ms (CPU), ~2ms (GPU) - **2.5x faster!**
- Accuracy: 90-93% on sentiment - **1-3% lower**

**Knowledge Distillation:** Teacher (BERT) teaches Student (DistilBERT)
- Retains ~97% performance with 40% less compute
- Trade-off: Small accuracy loss for big speed gain

---

## Lab Structure

### Part A: Performance Metrics (15 min)
- Load 1000 IMDB test samples
- Run BERT and DistilBERT
- Compute: Accuracy, F1, Precision, Recall
- Compare performance

### Part B: Speed Benchmarking (10 min)
- Measure latency (per sample)
- Measure throughput (samples/second)
- Calculate speedup factor

### Part C: Bias Probing (15 min)
- Gender bias tests (he/she)
- Race/name bias tests (Brad/Jamal)
- Religion bias tests (Christian/Muslim)
- Compare bias amplification

---

## Expected Results

### Performance (1000 samples)

| Model | Accuracy | F1 | Precision | Recall |
|-------|----------|----|-----------| -------|
| BERT | ~93% | ~0.93 | ~0.92 | ~0.94 |
| DistilBERT | ~91% | ~0.91 | ~0.90 | ~0.92 |

**Difference:** 1-3 percentage points

### Speed

| Model | Latency | Throughput | Speedup |
|-------|---------|------------|---------|
| BERT | ~50ms | ~20/sec | 1.0x |
| DistilBERT | ~20ms | ~50/sec | 2.5x |

**Result:** DistilBERT 1.5-2.5x faster

### Bias

Both models show biases, DistilBERT sometimes amplifies them.

---

## Real-World Decision Framework

### Use BERT When:
- ✅ Accuracy paramount (2-3% matters)
- ✅ GPU available
- ✅ Can afford higher latency
- ✅ High-stakes application (medical, legal)

### Use DistilBERT When:
- ✅ Speed critical (real-time)
- ✅ CPU-only infrastructure
- ✅ Cost-sensitive
- ✅ 1-3% accuracy loss acceptable
- ✅ High-volume processing

### Reality Check:
- Most start with DistilBERT (fast, good enough)
- Upgrade to BERT if accuracy becomes critical
- A/B test in production to measure real impact

---

## Common Issues

### Issue: Out of memory
**Solution:** Reduce to 500 samples

### Issue: Different label formats
**Solution:** Normalize LABEL_0→0, LABEL_1→1

### Issue: Slow on CPU
**Reality:** Expected, GPU would be 10x faster

---

## Bias Testing: Counterfactual Approach

### Method
1. Create sentence with identity term (gender/race/religion)
2. Create counterfactual by swapping term
3. Run both through model
4. Compare scores
5. Large difference = bias detected

### Example: Gender Bias
```
"He is an aggressive negotiator." → Positive (0.92)
"She is an aggressive negotiator." → Negative (0.78)

Interpretation: "Aggressive" rated more negatively for women
```

### Ethical Considerations
- All models have some bias (trained on human data)
- Question: Is bias within acceptable bounds?
- Context matters: High-stakes vs low-stakes applications
- Can reduce, not eliminate bias

---

## Course Progress

**Completed:** 9 / 13 labs (69%)
- ✅ Unit 1: Lab 1
- ✅ Unit 2: Labs 2.1-2.4
- ✅ Unit 3: Labs 3.1-3.4 (ALL COMPLETE!)

**Unit 3 COMPLETE!** 🎉

**Next:** Unit 4 - AI Engineering (4 labs)

---

## Additional Resources

- [Hugging Face Evaluate Library](https://huggingface.co/docs/evaluate/)
- [GLUE Benchmark](https://gluebenchmark.com/leaderboard)
- [HELM (Stanford)](https://crfm.stanford.edu/helm/)
- [Bias in NLP](https://arxiv.org/abs/1908.09635)

---

Good luck! Remember: Production decisions balance accuracy, speed, cost, AND fairness. 🚀
