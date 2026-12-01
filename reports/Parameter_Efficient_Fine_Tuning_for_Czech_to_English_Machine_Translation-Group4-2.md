# Parameter-Efficient Fine-Tuning for Czech-to-English Machine Translation

**Andreia Alexa, Yu Chien Lin, Diana Mikova, Jie Huang**

---

## Abstract

We present a comparative study of parameter-efficient fine-tuning (PEFT) methods for Czech-to-English machine translation using facebook/nllb-200-distilled-600M as the backbone model. We evaluate LoRA, IA3, and prefix tuning against a zero-shot baseline and full fine-tuning under a shared training and evaluation setup. Experiments use a 48,000-sentence subset of the WMT18 Czech-English dataset; all systems are evaluated on a shared 1,000-sentence test set using BLEU, chrF, and COMET. LoRA achieved the strongest PEFT result (31.70 BLEU, 57.82 chrF) while updating only 1.18M parameters (0.19% of the model), marginally outperforming full fine-tuning on lexical metrics while remaining within 0.002 COMET points. Prefix tuning reached 30.65 BLEU with 1.2M trainable parameters (0.20%), and IA3 achieved 30.26 BLEU with the smallest parameter footprint (560K, 0.09%). All three PEFT methods substantially outperformed the zero-shot baseline, demonstrating that targeted parameter updates to a pretrained multilingual model are sufficient to recover most of the quality gains of full fine-tuning at a fraction of the cost.

---

## 1 Introduction

Large multilingual machine translation models such as NLLB-200 (Costa-jussà et al., 2022) provide strong translation quality across many language pairs, but adapting them to a specific domain or language pair through full fine-tuning is computationally expensive. Full fine-tuning updates all model parameters, requiring significant GPU memory and training time, and can lead to overfitting when training data is limited.

Parameter-efficient fine-tuning (PEFT) offers a practical alternative by updating only a small subset of parameters while keeping pretrained weights frozen. PEFT methods reduce training cost, memory requirements, and the number of parameters that must be stored per adapted model, while generally preserving most of the quality gains of full fine-tuning.

Czech-to-English translation provides a demanding test case for PEFT methods. Czech is morphologically rich, with extensive case inflection, grammatical agreement across gender and number, and relatively free word order. These structural properties differ substantially from English, requiring the model to identify Czech grammatical relations expressed through morphology and re-express them through English syntax and function words. Evaluating how well lightweight adaptation methods handle this structural mismatch is the central concern of this study.

We investigate three PEFT methods — LoRA, IA3, and prefix tuning — applied to NLLB-200-distilled-600M for Czech-to-English translation, comparing them against a zero-shot baseline and full fine-tuning.

Our main contributions are:

- A controlled comparison of three PEFT methods for Czech-to-English machine translation using the same backbone model, dataset, and evaluation pipeline.
- A LoRA ablation study examining the effects of rank, learning rate, target modules, dropout, and training duration.
- A practical comparison of translation quality, parameter efficiency, training speed, and implementation complexity across methods.
- A qualitative analysis of Czech-specific translation challenges, including case marking, word order, verb aspect, and named entities.

---

## 2 Background and Related Work

Recent work has established that PEFT methods can match or approach full fine-tuning performance across many NLP tasks while training only a small fraction of model parameters. LoRA (Hu et al., 2022), IA3 (Liu et al., 2022), and prefix tuning (Li & Liang, 2021) represent three distinct strategies for introducing task-specific adaptation without modifying pretrained weights. Prior work has demonstrated PEFT effectiveness for multilingual generation and low-resource settings (He et al., 2022), though direct comparisons for Czech-to-English translation with NLLB remain limited.

### 2.1 Czech-to-English Machine Translation

Czech is a morphologically rich language with a fusional inflectional system marking case, number, gender, and aspect through suffixes and stem alternations. Word order in Czech is relatively free and encodes information structure (topic–focus articulation) rather than grammatical role, whereas English relies on fixed syntactic positions and function words to convey the same information. Czech-to-English translation therefore requires the model to decompose Czech morphological structure to recover grammatical relations and re-express them through English syntax — a non-trivial structural mapping that tests how well PEFT updates generalize beyond the pretrained model's prior.

### 2.2 NLLB-200

NLLB-200 (No Language Left Behind; Costa-jussà et al., 2022) is a multilingual neural machine translation model trained to translate directly between 200 languages. It uses a standard encoder-decoder Transformer architecture with a shared SentencePiece vocabulary of 256,206 tokens. Source and target languages are specified via special language-tag tokens prepended to the input — ces_Latn for Czech, eng_Latn for English — which must be supplied at both tokenization and inference time. We use the 600M-parameter distilled variant throughout.

### 2.3 Parameter-Efficient Fine-Tuning Methods

The three methods studied here differ in where and how trainable components are introduced.

**LoRA** (Hu et al., 2022) keeps the original weight matrices frozen and adds small trainable low-rank decompositions alongside selected projection layers. For a frozen weight matrix W, LoRA introduces a low-rank update ΔW = BA, where B ∈ ℝ^{d×r} and A ∈ ℝ^{r×k} are learned while W remains fixed. The rank r controls the capacity of the update; a scaling factor α/r is applied at inference. Because LoRA modifies the direction of linear transformations directly, it is more expressive than methods that only rescale existing activations.

**IA3** (Liu et al., 2022) trains learned element-wise scaling vectors that rescale selected activation streams — specifically key/value projections and feed-forward intermediate states. No new representational dimensions are introduced; the model learns to amplify or suppress existing directions. This makes IA3 highly parameter-efficient, though less flexible than LoRA, which can introduce new linear directions through its rank decomposition.

**Prefix tuning** (Li & Liang, 2021) keeps all model weights frozen and prepends a set of learnable virtual token embeddings to the key and value matrices of each Transformer layer. These prefix vectors influence attention patterns throughout the network without modifying any weights, making prefix tuning the most architecturally uninvasive of the three methods.

### 2.4 Evaluation Metrics

We use three complementary automatic metrics. **BLEU** (Papineni et al., 2002) measures n-gram precision against a reference translation and serves as the primary lexical overlap metric. **chrF** (Popović, 2015) computes character-level F-score, making it more robust to the morphological variation characteristic of Czech. **COMET** (Rei et al., 2020) is a neural metric trained on human judgements of translation adequacy and fluency; we use the wmt22-comet-da checkpoint. Because BLEU and COMET measure partially different properties — surface n-gram overlap versus semantic adequacy — we report all three metrics throughout and examine their disagreements in Section 6.1.

---

## 3 Experimental Setup

### 3.1 Dataset

We use the WMT18 Czech-English dataset accessed through the Hugging Face datasets library (charlie0831/wmt18-cs-en-preprocessed). Each example contains a Czech source sentence and an English reference translation. Czech diacritics and UTF-8 characters are preserved throughout preprocessing.

### 3.2 Filtering and Splits

We removed sentence pairs with fewer than two tokens on either side and any examples with empty or non-string fields. The data were split using a fixed random seed (42). Training is capped at 48,000 sentence pairs to keep computation feasible across all methods.

| Split | Examples | Purpose |
|---|:---:|---|
| Train | 48,000 | Fine-tuning |
| Validation | 1,000 | Hyperparameter selection, early stopping |
| Test | 1,000 | Final evaluation (held out until scoring) |

### 3.3 Preprocessing

Text is tokenized using the NllbTokenizer with language identifiers ces_Latn (source) and eng_Latn (target). Maximum sequence length is set to 512 tokens for both source and target; sequences longer than this threshold are truncated and shorter ones are padded. This length is sufficient to capture the full content of the sentence pairs in this dataset without significant truncation.

### 3.4 Evaluation

All systems are evaluated using a shared script on the same 1,000-sentence test set. BLEU and chrF are computed with sacrebleu; COMET is computed with the wmt22-comet-da checkpoint via unbabel-comet. All generation uses beam search with beam size 4 and a maximum of 256 new tokens.

---

## 4 Methods

### 4.1 Zero-Shot Baseline

We evaluate facebook/nllb-200-distilled-600M without any fine-tuning as the lower-bound reference. No parameters are updated; the model is applied directly to the test set using the generation settings described in Section 3.4.

### 4.2 Full Fine-Tuning

Full fine-tuning updates all 600M parameters and serves as the upper-bound reference. We train for 3 epochs with an effective batch size of 128, learning rate 5e-5, linear warmup over 500 steps, and weight decay 0.01. Training uses fp16 mixed precision and gradient checkpointing. The checkpoint with the lowest validation loss is selected for inference.

### 4.3 LoRA

We apply LoRA to the query and value projections (q_proj, v_proj) of all attention layers by default, with the scaling factor set to α/r throughout. We conduct an ablation study over five factors: rank r ∈ {4, 8, 16}, learning rate ∈ {1e-4, 3e-4, 5e-4}, target modules (q,v vs. q,k,v,o), LoRA dropout ∈ {0.05, 0.10}, and training epochs ∈ {1, 3}. All LoRA runs use an effective batch size of 16 (batch size 1, gradient accumulation 16) with a linear learning rate schedule. The trainable parameter count ranges from 590K (r=4, 0.10% of the model) to 2.36M (r=16, 0.38%); the primary configuration (r=8) yields 1.18M parameters (0.19%).

### 4.4 IA3

We apply IA3 scaling vectors to the k_proj, v_proj, and wi_1 modules, introducing approximately 560K trainable parameters (0.09% of the model). All IA3 experiments train for 3 epochs with a batch size of 8 augmented by gradient accumulation. We ablate over three learning rates — 5e-4, 3e-3, and 1e-2 — to examine the sensitivity of this method to its primary hyperparameter.

### 4.5 Prefix Tuning

We experiment with prefix lengths of 20 and 50 virtual tokens. Configurations vary learning rate (5e-3, 1e-3), number of epochs (3, 5), and learning rate schedule (linear, cosine). The 20-token configuration introduces 491K trainable parameters (0.08%); the 50-token variant introduces 1.2M (0.20%).

---

## 5 Results

### 5.1 Main Results

Table 1 reports the best result for each system. All fine-tuned systems substantially outperform the zero-shot baseline, confirming that supervised adaptation is valuable even with a limited 48,000-sentence training set.

| System | Trainable params | BLEU | chrF | COMET |
|---|:---:|:---:|:---:|:---:|
| NLLB-200 zero-shot | 0 | 23.04 | 50.11 | 0.741 |
| Full fine-tuning | 600M (100%) | 31.15 | 57.47 | **0.833** |
| LoRA | 1.18M (0.19%) | **31.70** | **57.82** | 0.831 |
| IA3 | 560K (0.09%) | 30.26 | 56.83 | 0.828 |
| Prefix tuning | 1.2M (0.20%) | 30.65 | 57.00 | 0.830 |

**Table 1**: Best result per system on the WMT18 CS→EN test set (n=1,000). Best value per column is bolded. LoRA and prefix tuning report the best-per-method configuration; IA3 reports lr=1e-2.

LoRA achieves the highest BLEU (31.70) and chrF (57.82), marginally above full fine-tuning (+0.55 BLEU, +0.35 chrF) while using 0.19% of its parameters. Full fine-tuning achieves the highest COMET (0.833), narrowly above LoRA (0.831). Prefix tuning and IA3 trail LoRA by approximately 1.0–1.5 BLEU points but remain substantially above zero-shot. We examine the BLEU–COMET divergence in Section 6.1.

### 5.2 LoRA Ablation

Table 2 reports a representative selection of LoRA configurations; the complete set of runs is provided in Appendix B.

| Experiment | r/α | LR | Targets | Ep | BLEU | chrF | COMET |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| r4-a16-lr5e4-qv | 4/16 | 5e-4 | q,v | 1 | 31.44 | 57.75 | 0.832 |
| **r8-a32-lr3e4-qv** | **8/32** | **3e-4** | **q,v** | **1** | **31.70** | **57.82** | 0.831 |
| r8-a32-lr3e4-qv | 8/32 | 3e-4 | q,v | 3 | 31.27 | 57.53 | 0.832 |
| r8-a32-lr5e4-qkvo | 8/32 | 5e-4 | q,k,v,o | 1 | 31.20 | 57.63 | 0.831 |
| r8-a32-lr5e4-qv-d05* | 8/32 | 5e-4 | q,v | 1 | 31.19 | 57.46 | 0.831 |
| r16-a32-lr5e4-qv | 16/32 | 5e-4 | q,v | 3 | 31.26 | 57.58 | 0.832 |

**Table 2**: Selected LoRA ablation results (CS→EN, WMT18 test, n=1,000). *dropout=0.05; all other runs use dropout=0.10. Best configuration in bold.

The best configuration (r=8, α=32, lr=3e-4, 1 epoch) achieves 31.70 BLEU. Learning rate is the strongest factor: at lr=3e-4, training beyond one epoch degrades BLEU (31.70→31.27), while at lr=1e-4 additional epochs are beneficial (31.20→31.54), indicating the model has not converged by epoch 1 at that rate. Rank has minimal impact — r=4, r=8, and r=16 all converge to approximately 31.26 BLEU at 3 epochs — and expanding the target modules from q,v to q,k,v,o does not improve results at the same learning rate.

### 5.3 IA3 Results

| Experiment | LR | Epochs | BLEU | chrF | COMET |
|---|:---:|:---:|:---:|:---:|:---:|
| IA3-lr5e-4 | 5e-4 | 3 | 27.61 | 55.30 | 0.812 |
| IA3-lr3e-3 | 3e-3 | 3 | 26.24 | 54.26 | 0.807 |
| **IA3-lr1e-2** | **1e-2** | 3 | **30.26** | **56.83** | **0.828** |

**Table 3**: IA3 results. All experiments use k_proj, v_proj, wi_1 modules with ~560K trainable parameters (0.09%).

IA3 is highly sensitive to learning rate. The two lower rates severely underfit, producing 26–28 BLEU; at lr=1e-2 the method reaches 30.26 BLEU and 0.828 COMET, closing much of the gap with LoRA.

### 5.4 Prefix Tuning Results

| Experiment | Params | Virtual tokens | Ep | LR | Scheduler | BLEU | chrF | COMET |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| PT-Exp1 | 491K (0.08%) | 20 | 3 | 5e-3 | linear | 30.55 | 56.98 | 0.828 |
| **PT-Exp2** | **1.2M (0.20%)** | 50 | 5 | 5e-3 | linear | **30.65** | **57.00** | **0.830** |
| PT-Exp3 | 491K (0.08%) | 20 | 3 | 1e-3 | cosine | 30.53 | 56.99 | 0.827 |

**Table 4**: Prefix tuning results.

All three configurations cluster within 0.12 BLEU of each other (30.53–30.65). PT-Exp2's marginal improvement over PT-Exp1 (+0.10 BLEU, +0.02 chrF) does not justify doubling trainable parameters and adding two training epochs. The near-identical scores of PT-Exp1 and PT-Exp3 confirm that the scheduler and lower learning rate have negligible effect at this prefix length.

### 5.5 Practical Comparison

| Method | Trainable params | Training time | Throughput | Notes |
|---|:---:|:---:|:---:|---|
| Full fine-tuning | 600M (100%) | [fill in] | [fill in] | fp16, gradient checkpointing |
| LoRA | 1.18M (0.19%) | ~45 min | 17.9 samples/sec | q_proj, v_proj; r=8 |
| IA3 | 560K (0.09%) | ~29 min | 83.0 samples/sec | k_proj, v_proj, wi_1 |
| Prefix tuning | 491K–1.2M (0.08–0.20%) | ~15–20 min | [fill in] | Colab T4 GPU |

**Table 5**: Practical comparison for the best-performing configuration of each method. Training time and throughput are approximate.

IA3 is the fastest method at ~83 samples/sec and trains in approximately 29 minutes, reflecting its minimal per-parameter overhead. LoRA is slower (~18 samples/sec, ~45 min) due to its larger adapter matrices, but achieves higher translation quality. Prefix tuning is the simplest to implement and trains quickly even on commodity hardware.

---

## 6 Analysis

### 6.1 Cross-Metric Patterns and Outliers

BLEU and chrF are strongly correlated across all runs. COMET, however, shows a systematic divergence from BLEU across the LoRA ablation. The configuration with the highest BLEU (r8-lr3e4-qv, 1 epoch; BLEU 31.70) has the lowest COMET among all fine-tuned systems (0.8309), while the configuration with the lowest fine-tuned BLEU (r8-lr5e4-qv, 3 epochs; BLEU 31.05) achieves the second-highest COMET (0.8327). Full fine-tuning ranks last on BLEU among fine-tuned systems but first on COMET (0.833).

This reversal follows a consistent pattern: COMET scores increase with training duration and with the amount of parameters updated, while BLEU scores peak early. We interpret this as COMET rewarding fluency and adequacy gains that accumulate with additional training, even when n-gram overlap with the reference decreases — a phenomenon consistent with metric disagreement findings reported in prior work (Glushkova et al., 2023). The practical implication is metric-dependent: if post-editing precision or lexical fidelity is the priority, the 1-epoch LoRA configurations are preferable; if human-perceived fluency and adequacy matter more, COMET rankings favour full fine-tuning or longer-trained LoRA. Notably, the full COMET range across all LoRA runs is only 0.0018, so these differences should not be over-interpreted.

### 6.2 Qualitative Analysis

Table 6 illustrates how systems handle Czech-specific linguistic features. [To be completed with representative translation examples from the best LoRA system and full fine-tuning output.]

| Feature | Source (CS) | Reference (EN) | System output | Observation |
|---|---|---|---|---|
| Case marking | [fill in] | [fill in] | [fill in] | [fill in] |
| Word order | [fill in] | [fill in] | [fill in] | [fill in] |
| Verb aspect | [fill in] | [fill in] | [fill in] | [fill in] |
| Named entity | [fill in] | [fill in] | [fill in] | [fill in] |

**Table 6**: Qualitative error analysis across Czech-specific linguistic features.

### 6.3 Czech-Specific Error Patterns

[To be completed. Key phenomena to address: (1) case-marking errors and prepositional phrase rendering, where accusative and genitive constructions can map to different English prepositions; (2) free word order in Czech leading to non-canonical English clause structure; (3) Czech perfective/imperfective aspect distinction and its mapping to English tense–aspect; (4) Czech pro-drop and subject inference; (5) named entity handling, including transliteration and gender agreement; (6) noisy training examples that produce malformed outputs across all methods.]

---

## 7 Discussion

The central finding is that LoRA achieves quality comparable to full fine-tuning with 0.19% of its parameters. The BLEU and chrF advantage of LoRA over full fine-tuning is small enough to fall within single-run variance; the more reliable conclusion is parity, not superiority. For Czech-to-English adaptation, targeted rank-decomposition updates to attention projections capture most of the benefit of updating all 600M parameters.

The COMET results complicate this picture and deserve explicit discussion. Full fine-tuning leads on COMET despite trailing on BLEU, while the best BLEU-scoring LoRA configuration scores lowest on COMET. This is not noise: the pattern is directionally consistent across all 11 LoRA runs. If human-perceived translation quality is the deployment criterion, this study does not support the conclusion that LoRA surpasses full fine-tuning — it supports the conclusion that the two are roughly equivalent by different measures.

IA3's sensitivity to learning rate is a practical concern. Performance ranges from 26.24 to 30.26 BLEU across only three learning rates — a span larger than the entire difference between any two PEFT methods at their best configurations. The optimal rate (1e-2) is unusually high by MT fine-tuning norms, suggesting that IA3's scaling vectors need a strong gradient signal to overcome the effective prior imposed by the frozen pretrained weights. Practitioners should expect IA3 to require more careful tuning than LoRA.

Prefix tuning is the most stable method across configurations but also the most limited in expressivity. All three prefix tuning runs cluster within 0.12 BLEU of each other, and none approaches LoRA's best result. This plateau is consistent with the theoretical account that virtual token prefixes steer the model through its existing representational space, while LoRA introduces new linear directions. For Czech-to-English, where the structural transformation from source to target is non-trivial, this additional expressive capacity appears to matter.

---

## 8 Conclusion

We compared full fine-tuning and three parameter-efficient fine-tuning methods for Czech-to-English translation with NLLB-200-distilled-600M on a 48,000-sentence subset of WMT18. All fine-tuned systems substantially outperformed zero-shot translation (+7–9 BLEU), confirming that even limited supervised adaptation yields large quality gains over the pretrained baseline.

LoRA achieved the strongest PEFT result (31.70 BLEU, 0.19% of parameters) and was competitive with full fine-tuning across all three metrics. Prefix tuning and IA3 reached 30.65 and 30.26 BLEU respectively — below LoRA, but well above zero-shot — with smaller parameter footprints and simpler training pipelines. A systematic divergence between BLEU and COMET rankings, with COMET favouring longer-trained and more parameter-rich configurations, underscores the importance of reporting multiple metrics and of not treating any single score as definitive.

For practitioners, LoRA offers the best quality-efficiency balance in this setting. IA3 and prefix tuning are viable alternatives when minimizing trainable parameters or training time is the primary constraint, but each comes with tradeoffs: IA3 requires careful learning-rate search, and prefix tuning appears to plateau below LoRA in a structurally demanding translation direction.

---

## Limitations

This study is limited in several respects. First, we evaluate on a 48,000-sentence subset of WMT18 rather than the full training set; scaling to more data might narrow the gap between methods or change their relative ordering. Second, each configuration is evaluated in a single run without statistical significance testing; the observed differences, particularly on COMET where the range across all LoRA runs is 0.0018, should be treated as indicative rather than conclusive. Third, the backbone model was pretrained on multilingual corpora that likely include Czech-English data, so data contamination cannot be ruled out and may inflate all reported scores relative to a genuinely unseen domain. Fourth, our hyperparameter search is limited by compute; more extensive ablations might improve IA3 and prefix tuning results and close the gap with LoRA further.

---

## Ethics Statement

This project uses a publicly available machine translation dataset and a publicly released pretrained model. No private or personally collected data was used. Machine translation outputs can contain incorrect, incomplete, or misleading translations, particularly for ambiguous or context-dependent sentences. Systems may also reflect biases present in the pretraining or fine-tuning corpora. Outputs should not be used in high-stakes settings without human review.

---

## Acknowledgements

[Optional: course, instructor, teaching assistants.]

---

## References

Costa-jussà, M. R., et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. *arXiv preprint arXiv:2207.04672*.

Glushkova, T., Zerva, C., Rei, R., & Martins, A. F. T. (2023). Revisiting MT Evaluation: There Is No Simple Fix. In *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics*, pp. 1016–1031.

He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., & Neubig, G. (2022). Towards a Unified View of Parameter-Efficient Transfer Learning. In *Proceedings of ICLR 2022*.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. In *Proceedings of ICLR 2022*.

Li, X. L., & Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. In *Proceedings of ACL-IJCNLP 2021*, pp. 4582–4597.

Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., & Raffel, C. (2022). Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning. In *Proceedings of NeurIPS 2022*.

Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: A Method for Automatic Evaluation of Machine Translation. In *Proceedings of ACL 2002*, pp. 311–318.

Popović, M. (2015). chrF: Character n-gram F-score for Automatic MT Evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pp. 392–395.

Rei, R., Stewart, C., Farinha, A. C., & Lavie, A. (2020). COMET: A Neural Framework for MT Evaluation. In *Proceedings of EMNLP 2020*, pp. 2685–2702.

---

## Appendix A: Division of Work

| Person | Responsibility |
|---|---|
| Jie Huang | Zero-shot and full fine-tuning baselines, shared evaluation script, dependency standardization |
| Yu Chien Lin | IA3 fine-tuning, dataset extraction |
| Andreia Alexa | LoRA fine-tuning, methodology |
| Diana Mikova | Prefix tuning, error analysis |
| Everyone | Evaluation, analysis, dedicated report sections, and slides |

---

## Appendix B: LoRA Full Results

All 11 LoRA runs, sorted by BLEU. The checkpoint (ckpt) run evaluates an intermediate checkpoint at approximately 1,000 steps (~0.3 epochs), not a final model.

| Experiment | r | α | LR | Targets | Dropout | Epochs | Eval Loss | BLEU | chrF | COMET |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| r8-a32-lr3e4-qv-1ep | 8 | 32 | 3e-4 | q,v | 0.10 | 1 | 1.2608 | 31.70 | 57.82 | 0.8309 |
| r8-a32-lr1e4-qv-3ep | 8 | 32 | 1e-4 | q,v | 0.10 | 3 | 1.2621 | 31.54 | 57.71 | 0.8316 |
| r4-a16-lr5e4-qv-1ep | 4 | 16 | 5e-4 | q,v | 0.10 | 1 | 1.2593 | 31.44 | 57.75 | 0.8318 |
| r8-a32-lr3e4-qv-3ep | 8 | 32 | 3e-4 | q,v | 0.10 | 3 | 1.2553 | 31.27 | 57.53 | 0.8322 |
| r4-a16-lr5e4-qv-3ep | 4 | 16 | 5e-4 | q,v | 0.10 | 3 | 1.2558 | 31.26 | 57.60 | 0.8321 |
| r16-a32-lr5e4-qv-3ep | 16 | 32 | 5e-4 | q,v | 0.10 | 3 | 1.2573 | 31.26 | 57.58 | 0.8324 |
| r4-a16-lr5e4-qv (ckpt) | 4 | 16 | 5e-4 | q,v | 0.10 | ~0.3 | 1.2795 | 31.29 | 57.62 | 0.8303 |
| r8-a32-lr5e4-qkvo-1ep | 8 | 32 | 5e-4 | q,k,v,o | 0.10 | 1 | 1.2552 | 31.20 | 57.63 | 0.8313 |
| r8-a32-lr1e4-qv-1ep | 8 | 32 | 1e-4 | q,v | 0.10 | 1 | 1.2795 | 31.20 | 57.66 | 0.8310 |
| r8-a32-lr5e4-qv-d05-1ep | 8 | 32 | 5e-4 | q,v | 0.05 | 1 | 1.2591 | 31.19 | 57.46 | 0.8312 |
| r8-a32-lr5e4-qv-3ep | 8 | 32 | 5e-4 | q,v | 0.10 | 3 | 1.2605 | 31.05 | 57.46 | 0.8327 |
