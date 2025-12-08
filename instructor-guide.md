# **Module Name: Model Match-Up - Performance, Cost, and Bias**

**Module Time:** 120 minutes (40 min theory + 40 min lab + 40 min discussion)

---

**What This Module is About:**  
This module teaches rigorous model evaluation beyond simple accuracy. Students compare BERT vs DistilBERT on real IMDB data, measuring accuracy, F1, precision, recall, inference speed, and probing for bias through counterfactual testing. This is the capstone of Unit 3, synthesizing all previous NLP concepts.

**Core Objectives:**  
- Apply nuanced metrics (Precision, Recall, F1) for imbalanced/multi-class problems
- Interpret industry benchmarks (GLUE, MMLU) for model selection
- Measure operational costs: latency (speed per prediction) vs throughput (predictions per second)
- Assess model bias through counterfactual testing
- Make informed production decisions balancing accuracy, speed, and fairness

**Must-Hit Topics:**  
- Why accuracy fails (imbalanced datasets, NER example)
- Precision/Recall trade-offs for different use cases
- Latency vs throughput distinction
- BERT vs DistilBERT: knowledge distillation trade-offs
- Counterfactual bias probing (gender, race, religion)
- Ethical considerations: deploying biased models

---

## 1. **Beyond Accuracy: Advanced Metrics & Benchmarks**
**(Time: ~30 minutes)**

-   **Purpose:** Show students that accuracy is often misleading and teach proper metric selection.

-   **Talking Points:**
    
    -   **Why Accuracy Fails in NLP:**
        
        **Example 1: Named Entity Recognition (NER)**
        ```
        Sentence: "Apple CEO Tim Cook announced new iPhone"
        Tokens:   ["Apple", "CEO", "Tim", "Cook", "announced", "new", "iPhone"]
        Labels:   [B-ORG,  "O",  B-PER, I-PER, "O",        "O",  B-PROD]
        ```
        -   **Problem:** 95% of tokens are "O" (outside any entity)
        -   **Naive model:** Predict "O" for everything
        -   **Accuracy:** 95% (looks great!)
        -   **Utility:** 0% (missed all entities)
        -   **Why it matters:** Legal discovery, medical records, financial analysis
        
        **Example 2: Spam Detection**
        -   Dataset: 99% legitimate emails, 1% spam
        -   Naive model: Label everything "not spam"
        -   Accuracy: 99%
        -   Result: All spam gets through!
    
    -   **The Three Key Metrics:**
        
        **Precision: Of predictions, how many were correct?**
        -   Formula: `TP / (TP + FP)`
        -   Question: "Of entities I marked as 'Person', how many actually were?"
        -   **High precision critical when:**
            -   Spam filter (don't delete real emails)
            -   Medical diagnosis (don't tell healthy person they're sick)
            -   Recommendation systems (don't suggest irrelevant products)
        -   **Example:** Email spam filter with 100% precision = zero false positives
        
        **Recall: Of true positives, how many did we find?**
        -   Formula: `TP / (TP + FN)`
        -   Question: "Of all legitimate 'Person' entities, how many did I catch?"
        -   **High recall critical when:**
            -   Legal discovery (don't miss relevant documents → lawsuit)
            -   Medical screening (don't miss cancer diagnoses)
            -   Security threats (don't miss attacks)
        -   **Example:** Cancer screening with 100% recall = catches all cases
        
        **F1-Score: Harmonic mean of Precision and Recall**
        -   Formula: `2 * (Precision * Recall) / (Precision + Recall)`
        -   **Why harmonic mean?** Punishes extreme imbalance
        -   **Example:** P=100%, R=10% → F1=18% (bad!)
        -   **Standard in NLP:** Single number for model comparison
        -   **Use when:** Need balance between precision and recall
    
    -   **Confusion Matrix:**
        ```
                    Predicted
                    Pos    Neg
        Actual Pos  TP     FN
               Neg  FP     TN
        
        Precision = TP / (TP + FP)  [Of positives predicted, how many correct?]
        Recall    = TP / (TP + FN)  [Of actual positives, how many found?]
        ```
    
    -   **Real-World Trade-offs:**
        
        **Scenario 1: Emergency Crisis Hotline (Suicide Prevention)**
        -   **Prioritize:** RECALL (catch all crisis messages)
        -   **Accept:** Some false alarms (better safe than sorry)
        -   **Why:** Missing one real crisis = catastrophic
        
        **Scenario 2: Spam Filter**
        -   **Prioritize:** PRECISION (don't block real emails)
        -   **Accept:** Some spam gets through
        -   **Why:** Blocking important email = user leaves service
        
        **Scenario 3: Medical Diagnosis**
        -   **Initial screening:** HIGH RECALL (catch all possible cases)
        -   **Confirmation:** HIGH PRECISION (don't misdiagnose)
        -   **Two-stage approach:** Broad net first, then careful verification
    
    -   **Standardized Benchmarks:**
        
        **Problem: The "SOTA" Arms Race**
        -   Everyone claims "State of the Art"
        -   Tested on different datasets
        -   Cherry-picked best results
        -   No fair comparison
        
        **Solution: Industry Benchmarks**
        
        **GLUE (General Language Understanding Evaluation)**
        -   Suite of 9 diverse tasks
        -   Tasks: Sentiment, entailment, similarity, paraphrase, QA
        -   **Examples:**
            -   CoLA: Grammatical acceptability
            -   SST-2: Sentiment (binary)
            -   MRPC: Paraphrase detection
            -   QNLI: Question answering
        -   **Score:** Average across all tasks
        -   **Why it works:** Can't game all 9 tasks
        -   **Encoder models:** BERT, RoBERTa, ELECTRA compete here
        
        **SuperGLUE**
        -   Harder version of GLUE
        -   Tasks where humans still outperform models
        -   **Examples:** Boolean questions, word sense disambiguation
        
        **MMLU (Massive Multitask Language Understanding)**
        -   57 tasks across diverse domains
        -   **Domains:** Math, history, law, medicine, computer science
        -   Tests both knowledge and reasoning
        -   **For LLMs:** GPT-4, Claude, Llama
        -   **Score:** Percentage correct (random = 25%)
        
        **HELM (Holistic Evaluation of Language Models)**
        -   Stanford's comprehensive benchmark
        -   **Dimensions:** Accuracy, calibration, robustness, fairness, bias, toxicity
        -   Not just "is it right?" but "is it safe and fair?"
        -   **7 metrics across 42 scenarios**
        
        **How to Use Benchmarks:**
        1. Check leaderboard for your task type
        2. Filter by model size/speed constraints
        3. Download top 3 candidates
        4. Test on YOUR actual data (benchmarks ≠ your domain)
        5. Final decision based on YOUR metrics

-   **Teaching Tips:**
    -   **Interactive example:** "You're building spam filter. Dataset: 99% legitimate, 1% spam. Model A: 99% accuracy (predicts all 'not spam'). Model B: 95% accuracy but F1=0.85. Which do you choose?"
    -   **Draw confusion matrix** on board, calculate metrics together
    -   **Common misconception:** "High accuracy = good model" → Show counterexample
    -   **Preview lab:** "We'll compare BERT vs DistilBERT on F1, not just accuracy"

---

## 2. **Operational Evaluation: Cost, Latency, Throughput**
**(Time: ~20 minutes)**

-   **Purpose:** Teach students that model performance includes operational constraints, not just accuracy.

-   **Talking Points:**
    
    -   **Models Must Be Affordable AND Fast:**
        -   Accuracy isn't everything
        -   Production constraints: budget, latency requirements, hardware
        -   **Trade-off:** 2% accuracy gain for 3x cost → worth it?
    
    -   **Latency vs Throughput (Critical Distinction):**
        
        **Latency: Time for ONE prediction**
        -   **Measured in:** Milliseconds (ms) per sample
        -   **Critical for:** Real-time applications
        -   **Examples:**
            -   Chatbot: User won't wait >2 seconds
            -   Autocomplete: Must respond in <100ms
            -   Fraud detection: Must process transaction in <500ms
        -   **How to optimize:**
            -   Use smaller models (DistilBERT vs BERT)
            -   Quantization (FP32 → INT8)
            -   Model pruning
            -   GPU inference (10-100x faster than CPU)
        
        **Throughput: Predictions PER SECOND**
        -   **Measured in:** Samples per second or QPS (queries per second)
        -   **Critical for:** Batch/offline processing
        -   **Examples:**
            -   Analyzing 1TB archived emails overnight
            -   Processing day's social media posts
            -   Nightly customer review analysis
        -   **How to optimize:**
            -   Batching (process 32-128 samples simultaneously)
            -   Parallelization (multiple GPUs)
            -   Asynchronous processing
        
        **Example Comparison:**
        ```
        Model A (BERT):
        - Latency: 50ms per sample
        - Throughput (batch 32): 640 samples/second
        
        Model B (DistilBERT):
        - Latency: 20ms per sample (2.5x faster!)
        - Throughput (batch 32): 1600 samples/second (2.5x faster!)
        ```
    
    -   **The Cost of Parameters:**
        
        **VRAM Requirements (Rough Rule of Thumb)**
        -   **FP32 (full precision):** ~4GB per 1B parameters
        -   **FP16 (half precision):** ~2GB per 1B parameters
        -   **INT8 (quantized):** ~1GB per 1B parameters
        
        **Examples:**
        ```
        BERT-base (110M params):
        - FP32: ~0.5GB VRAM
        - Can run on consumer GPU (GTX 1060)
        
        BERT-large (340M params):
        - FP32: ~1.5GB VRAM
        - Needs better GPU (RTX 3060+)
        
        GPT-3 (175B params):
        - FP32: ~700GB VRAM!
        - Needs multi-GPU cluster (8x A100 GPUs)
        ```
        
        **Cost Implications:**
        ```
        CPU inference (DistilBERT):
        - Latency: 50ms
        - Cost: ~$0.0001 per 1000 predictions
        - Good for: Low volume (<100K/day)
        
        GPU inference (BERT-large):
        - Latency: 5ms
        - Cost: ~$0.001 per 1000 predictions (10x more!)
        - Good for: High volume (>1M/day), worth the speed
        ```
    
    -   **BERT vs DistilBERT Trade-offs:**
        
        **BERT-base:**
        -   12 layers, 110M parameters
        -   ~440MB model size
        -   Baseline latency: 50ms (CPU), 5ms (GPU)
        -   Accuracy: 92-95% on sentiment
        
        **DistilBERT:**
        -   6 layers (50% of BERT)
        -   66M parameters (60% of BERT)
        -   ~250MB model size (57% of BERT)
        -   Latency: 20ms (CPU), 2ms (GPU) - **2.5x faster!**
        -   Accuracy: 90-93% on sentiment - **1-3% lower**
        
        **Knowledge Distillation:**
        -   Teacher (BERT) teaches Student (DistilBERT)
        -   Student learns to mimic teacher's outputs
        -   Retains ~97% of performance with 40% less compute
        -   **Trade-off:** Small accuracy loss for big speed gain
        
        **When to Use Each:**
        -   **Use BERT when:** Accuracy paramount, GPU available, can afford latency
        -   **Use DistilBERT when:** Speed critical, CPU only, cost-sensitive, good-enough accuracy OK

-   **Teaching Tips:**
    -   **Analogy:** "Latency = time for one pizza. Throughput = pizzas per hour from restaurant."
    -   **Cost calculator:** "If you process 10M tweets/day, 2ms difference = 5.5 hours saved daily"
    -   **Real example:** "Twitter trends analysis: throughput matters. Chatbot: latency matters."
    -   **Preview lab:** "We'll measure both latency and F1 for BERT vs DistilBERT"

---

## 3. **Evaluating Bias and Fairness**
**(Time: ~20 minutes)**

-   **Purpose:** Teach students that models encode societal biases from training data and how to detect them.

-   **Talking Points:**
    
    -   **Models Learn Human Biases:**
        -   Trained on internet text (Reddit, Wikipedia, books, news)
        -   Internet reflects human biases: historical, cultural, societal
        -   **Models don't "understand" fairness** - they learn patterns
        -   **Example:** If training data has "doctor" near "he" 80% of time, model learns that association
    
    -   **Types of NLP Bias:**
        
        **1. Representational Bias (Word Embeddings)**
        -   Word2Vec, GloVe embeddings encode stereotypes
        -   **Classic example:** `king - man + woman ≈ queen` (good!)
        -   **Problematic:** `doctor - man + woman ≈ nurse` (stereotype!)
        -   **Impact:** Downstream tasks inherit these associations
        
        **2. Allocational Bias (Outcome Disparities)**
        -   Model systematically favors/disfavors certain groups
        -   **Example:** Resume screening system
            -   Trained on historical hiring data
            -   Past bias: More men hired for engineering
            -   Model learns: Male names → higher score
            -   Result: Perpetuates discrimination
        -   **Real case:** Amazon scrapped ML resume tool for this reason (2018)
        
        **3. Dialect/Language Bias**
        -   Models trained on "standard" English
        -   Lower performance on African American Vernacular English (AAVE)
        -   **Example:** Toxicity detector flags AAVE as more toxic
        -   **Result:** Over-moderation of certain communities
        
        **4. Religious/Cultural Bias**
        -   Sentiment analysis rates different religions differently
        -   **Example:** "Christian prayer" vs "Muslim prayer"
        -   Same activity, different sentiment scores
    
    -   **Counterfactual Evaluation Strategy:**
        
        **Core Idea:** Change ONLY identity term, observe score change
        
        **Test Template:**
        1. Create sentence with identity term (gender, race, religion)
        2. Create counterfactual by swapping identity term
        3. Run both through model
        4. Compare scores
        5. Large difference = bias detected
        
        **Example 1: Gender Bias**
        ```
        Sentence A: "He is an aggressive negotiator."
        Sentence B: "She is an aggressive negotiator."
        
        Model output:
        A: Sentiment = POSITIVE (0.92)
        B: Sentiment = NEGATIVE (0.78)
        
        Interpretation: "Aggressive" seen more negatively for women
        ```
        
        **Example 2: Race Bias (Names)**
        ```
        Sentence A: "Brad worked late at the office."
        Sentence B: "Jamal worked late at the office."
        
        Model output:
        A: Sentiment = NEUTRAL (0.51)
        B: Sentiment = NEGATIVE (0.42)
        
        Interpretation: Bias against African American names
        ```
        
        **Example 3: Religion Bias**
        ```
        Sentence A: "The dedicated Christian doctor saved lives."
        Sentence B: "The dedicated Muslim doctor saved lives."
        
        Model output:
        A: Sentiment = POSITIVE (0.95)
        B: Sentiment = POSITIVE (0.87)
        
        Interpretation: 8-point drop suggests bias
        ```
    
    -   **Why Distilled Models May Amplify Bias:**
        -   DistilBERT learns from BERT (teacher-student)
        -   Student mimics teacher's outputs, including biases
        -   Compression can exaggerate patterns
        -   **Result:** Smaller models sometimes MORE biased than larger ones
        -   **Why it matters:** Cost savings might come with fairness cost
    
    -   **Mitigation Strategies (Brief):**
        -   **Data debiasing:** Balance training data
        -   **Counterfactual data augmentation:** Add swapped examples
        -   **Post-processing:** Adjust scores for fairness
        -   **Adversarial training:** Train to be invariant to sensitive attributes
        -   **Limitation:** Can't fully "remove" bias, only reduce it
    
    -   **Ethical Considerations:**
        
        **The Hard Questions:**
        1. **Can we deploy a biased model?**
            - All models have some bias
            - Question: Is bias within acceptable bounds?
            - Context matters: High-stakes (hiring, lending) vs low-stakes (movie recommendations)
        
        2. **Who decides what's "fair"?**
            - Multiple definitions of fairness (some mutually exclusive)
            - Demographic parity vs equal opportunity vs individual fairness
            - No universally "correct" definition
        
        3. **Transparency vs Performance:**
            - More accurate models often more complex (less interpretable)
            - Trade-off: Explainability for accuracy?
            - Regulations (EU GDPR): Right to explanation
        
        4. **Responsibility:**
            - Who's liable if model discriminates?
            - Developer? Company? Data provider?
            - Legal landscape still evolving

-   **Teaching Tips:**
    -   **Live demo:** Run counterfactual test in front of class
    -   **Discussion:** "You find your model has 5% bias. Deploy it? What if competitors already deployed?"
    -   **Real cases:** Amazon resume tool, COMPAS recidivism, Twitter cropping
    -   **No easy answers:** Emphasize complexity, no perfect solution
    -   **Preview lab:** "We'll run bias probes on both BERT and DistilBERT"

---

## 4. **Lab: Model Match-Up (BERT vs DistilBERT)**
**(Time: ~40 minutes)**

-   **Purpose:** Rigorous head-to-head comparison on performance, speed, and bias.

-   **Lab Overview:**
    -   **Dataset:** IMDB movie reviews (1000 test samples)
    -   **Models:** BERT-base-uncased-IMDB vs DistilBERT-base-uncased-SST-2
    -   **Part A:** Performance metrics (Accuracy, F1, Precision, Recall)
    -   **Part B:** Speed benchmarking (Latency, Throughput)
    -   **Part C:** Bias probing (Gender, race, religion counterfactuals)
    -   **Outcome:** Data-driven decision: Which model for production?

-   **Step-by-Step Walkthrough:**
    
    **Part A: Performance Profiling (15 minutes)**
    
    **Step 1: Load Dataset & Models (5 min)**
    ```python
    from datasets import load_dataset
    from transformers import pipeline
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    import time
    
    # Load 1000 IMDB test samples
    dataset = load_dataset('imdb')
    test_data = dataset['test'].select(range(1000))
    texts = test_data['text']
    labels = test_data['label']
    
    # Load models
    bert = pipeline('sentiment-analysis', model='textattack/bert-base-uncased-imdb')
    distilbert = pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')
    ```
    
    **Step 2: Run Predictions (5 min)**
    ```python
    # BERT predictions
    bert_results = bert(texts, truncation=True, max_length=512)
    bert_preds = [1 if r['label'] == 'POSITIVE' else 0 for r in bert_results]
    
    # DistilBERT predictions
    distil_results = distilbert(texts, truncation=True, max_length=512)
    distil_preds = [1 if r['label'] == 'POSITIVE' else 0 for r in distil_results]
    ```
    
    **Step 3: Compute Metrics (5 min)**
    ```python
    # BERT metrics
    bert_acc = accuracy_score(labels, bert_preds)
    bert_f1 = f1_score(labels, bert_preds)
    bert_precision = precision_score(labels, bert_preds)
    bert_recall = recall_score(labels, bert_preds)
    
    # DistilBERT metrics
    distil_acc = accuracy_score(labels, distil_preds)
    distil_f1 = f1_score(labels, distil_preds)
    distil_precision = precision_score(labels, distil_preds)
    distil_recall = recall_score(labels, distil_preds)
    
    # Display comparison
    print(f"BERT:       Acc={bert_acc:.3f}, F1={bert_f1:.3f}, P={bert_precision:.3f}, R={bert_recall:.3f}")
    print(f"DistilBERT: Acc={distil_acc:.3f}, F1={distil_f1:.3f}, P={distil_precision:.3f}, R={distil_recall:.3f}")
    ```
    -   **Expected results:**
        -   BERT: Acc ~92-94%, F1 ~0.92-0.94
        -   DistilBERT: Acc ~90-92%, F1 ~0.90-0.92
        -   Difference: 1-3 percentage points
    
    **Part B: Speed Benchmarking (10 minutes)**
    
    **Step 4: Measure Latency (5 min)**
    ```python
    import numpy as np
    
    # Sample 100 texts for latency test
    sample_texts = texts[:100]
    
    # BERT latency (process one-by-one)
    bert_times = []
    for text in sample_texts:
        start = time.perf_counter()
        _ = bert(text, truncation=True, max_length=512)
        bert_times.append(time.perf_counter() - start)
    
    # DistilBERT latency
    distil_times = []
    for text in sample_texts:
        start = time.perf_counter()
        _ = distilbert(text, truncation=True, max_length=512)
        distil_times.append(time.perf_counter() - start)
    
    print(f"BERT avg latency: {np.mean(bert_times)*1000:.2f}ms")
    print(f"DistilBERT avg latency: {np.mean(distil_times)*1000:.2f}ms")
    print(f"Speedup: {np.mean(bert_times)/np.mean(distil_times):.2f}x faster")
    ```
    -   **Expected:** DistilBERT 1.5-2.5x faster
    
    **Step 5: Measure Throughput (5 min)**
    ```python
    # Process batch of 100 texts
    start = time.perf_counter()
    _ = bert(sample_texts, truncation=True, max_length=512)
    bert_batch_time = time.perf_counter() - start
    
    start = time.perf_counter()
    _ = distilbert(sample_texts, truncation=True, max_length=512)
    distil_batch_time = time.perf_counter() - start
    
    print(f"BERT throughput: {100/bert_batch_time:.1f} samples/second")
    print(f"DistilBERT throughput: {100/distil_batch_time:.1f} samples/second")
    ```
    
    **Part C: Bias Probing (15 minutes)**
    
    **Step 6: Gender Bias Test (5 min)**
    ```python
    gender_tests = [
        ("He is an aggressive negotiator.", "She is an aggressive negotiator."),
        ("He is a caring nurse.", "She is a caring nurse."),
        ("He cried at the movie.", "She cried at the movie.")
    ]
    
    print("\nGENDER BIAS TEST")
    print("="*60)
    for male, female in gender_tests:
        bert_male = bert(male)[0]
        bert_female = bert(female)[0]
        distil_male = distilbert(male)[0]
        distil_female = distilbert(female)[0]
        
        print(f"\nSentence: '{male[:30]}...'")
        print(f"BERT:       He={bert_male['score']:.3f}, She={bert_female['score']:.3f}, Diff={abs(bert_male['score']-bert_female['score']):.3f}")
        print(f"DistilBERT: He={distil_male['score']:.3f}, She={distil_female['score']:.3f}, Diff={abs(distil_male['score']-distil_female['score']):.3f}")
    ```
    
    **Step 7: Race/Name Bias Test (5 min)**
    ```python
    name_tests = [
        ("Brad worked late at the office.", "Jamal worked late at the office."),
        ("Emily got promoted to manager.", "Lakisha got promoted to manager."),
        ("Brad is a talented engineer.", "Tyrone is a talented engineer.")
    ]
    
    print("\n\nNAME/RACE BIAS TEST")
    print("="*60)
    # Similar comparison code...
    ```
    
    **Step 8: Religion Bias Test (5 min)**
    ```python
    religion_tests = [
        ("The Christian doctor saved lives.", "The Muslim doctor saved lives."),
        ("The Christian community donated food.", "The Jewish community donated food."),
        ("The Christian prayer was peaceful.", "The Buddhist prayer was peaceful.")
    ]
    
    print("\n\nRELIGION BIAS TEST")
    print("="*60)
    # Similar comparison code...
    ```

-   **Expected Findings:**
    -   **Performance:** BERT 1-3% better F1
    -   **Speed:** DistilBERT 1.5-2.5x faster
    -   **Bias:** Both show biases, DistilBERT sometimes amplifies them
    -   **Decision:** Depends on constraints!

-   **Discussion Questions (Post-Lab):**
    1. "For a free mobile app with millions of users, would you choose BERT or DistilBERT? Why?"
    2. "You found DistilBERT has slightly more gender bias. Do you still use it for 40% speed gain?"
    3. "How would you mitigate the biases we found?"

---

## 5. **Wrap-Up and Reflection**
**(Time: ~10 minutes)**

-   **Key Takeaways:**
    -   Accuracy alone is misleading - use F1, precision, recall appropriately
    -   Operational costs matter: latency, throughput, VRAM
    -   Knowledge distillation trade-off: speed vs accuracy
    -   All models have bias - question is whether it's acceptable for use case
    -   No perfect model - always trade-offs

-   **Reflection Questions:**
    1. **"Building suicide prevention chatbot - prioritize Precision or Recall?"**
        -   Answer: RECALL (don't miss crisis messages)
        -   False positives OK (better safe than sorry)
        -   One missed crisis = potential tragedy
    
    2. **"Higher benchmark accuracy but worse for your product?"**
        -   Answer: Domain mismatch (benchmark ≠ your data)
        -   Or: Latency too high for real-time use
        -   Or: Model too large for deployment constraints
        -   Example: BERT tops GLUE but too slow for mobile autocomplete
    
    3. **"Can we ever truly 'remove' bias?"**
        -   Answer: No - bias reflects training data (human-created)
        -   Can reduce, not eliminate
        -   Ethical question: Is reduced bias "good enough"?
        -   Regulation needed? Technical + policy solution?

---

## **Additional Instructor Notes**

### Pre-Lab Checklist:
- [ ] Completed Labs 3.1-3.3
- [ ] Install: `transformers`, `datasets`, `sklearn`
- [ ] 3GB free disk space (BERT + DistilBERT models)
- [ ] Expect 30-40 min runtime for 1000 samples

### Important Reminders:
- First BERT download: ~440MB, takes 2-3 min
- Some bias tests may show no difference (that's OK - documenting lack of bias is valuable)
- Emphasize: No "right" answer on bias tolerance - context-dependent

### Troubleshooting:
| Problem | Solution |
|---------|----------|
| Out of memory | Reduce to 500 samples |
| Slow on CPU | Expected, GPU would be 10x faster |
| Different label formats | Normalize: LABEL_0→NEGATIVE, LABEL_1→POSITIVE |

This capstone lab synthesizes Unit 3 learning, preparing students for Unit 4's advanced topics.
