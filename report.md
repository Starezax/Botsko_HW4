---

title: Homework 1

author: Botsko Arsen

course: Artificial Intelligence · UCU

date: 2026-11-23

---

## 1. Data and validation

The train set contains 272,000 texts in English and German from eight domains. The train set is made up of 24.5% texts, 44.8% ai texts and 30.7% fusion texts.

The observations that guided my realisation from EDA were:
- 53% of the texts begin in the way as another text, usually a human text and its fusion versions. 75% Of the words in a fusion text are copied from the human text and the differences are spread throughout the whole text.
- The median length of the train set is 460 words and 65% of the texts in the train set do not fit into the 512‑token limit of XLM‑R.
- The test set differs slightly; it contains more Gutenberg and blog texts and fewer German texts (15% vs 19%) in the train set.

For validation, the train set was grouped by the 60 characters of each text and split by these groups, ensuring that a human text and its fusion version never appear on different sides of the split. From one fold I selected 40,000 texts for training and 10,000 texts for validation and all models are evaluated on the 10,000 validation texts.

## 2. Methods

1. Baseline: TF‑IDF on word 1‑2‑grams and character 2‑5‑grams, giving 600,000 features. A small search chose regression with C = 30.

2. Fine‑tuned encoders: XLM‑R base and mDeBERTa‑v3 base, trained for two epochs, learning rate 2e‑5, batch size 16.

3. Texts: I compared three ways to fit a long text into 512 tokens: using the first 510 tokens (head), using the first 255 and the last 255 tokens (head and tail) and averaging predictions over overlapping windows (chunking).

4. Perplexity and style: a LLM (Qwen2.5‑0.5B) reads the first 1,024 tokens of each text and outputs how likely and how predictable each token is. From this I calculate the Fast‑DetectGPT score and the variation of that score along the text. These features, plus style statistics such as punctuation, sentence length and vocabulary variety, are fed into a model.

5. I used a metamodel (regression) on top of the predictions from all models. After that I added a shift for each class, tuned to maximize macro‑F1. The shift is applied only if it improves the cross‑validated score.

## 3. Results (validation macro-F1, 10k texts)

| Model | macro-F1 | F1 human | F1 ai | F1 fusion |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.871 | 0.807 | 0.984 | 0.821 |
| XLM-R head and tail (reference) | 0.891 | 0.815 | 0.993 | 0.866 |
| XLM-R head | 0.845 | 0.757 | 0.986 | 0.793 |
| XLM-R head and tail with chunks | 0.773 | 0.550 | 0.990 | 0.779 |
| mDeBERTa head and tail | 0.907 | 0.851 | 0.993 | 0.877 |
| Perplexity + style LightGBM | 0.813 | 0.721 | 0.972 | 0.746 |
| Average of XLM-R and mDeBERTa | 0.907 | 0.845 | 0.994 | 0.882 |
| Stack of XLM-R and mDeBERTa | 0.918 | 0.871 | 0.995 | 0.889 |
| Stack of all 6 models + shift (final) | 0.941 | 0.907 | 0.997 | 0.919 |


On the leaderboard the final notebook achieved a score of 0.939. An extended version reached 0.959.

What worked:
- Head and tail performed better than head only. On the 6,500 texts it achieved 0.900 versus 0.823, largely due to fusion. Integrated Gradients showed that 61% of the evidence for fusion lies in the tail.
- mDeBERTa was the single model and averaging it with XLM‑R gives a small additional improvement.
- The metamodel produced the gain. Because the models focus on aspects, they correct each others mistakes.

What did not work:
- Averaging over windows made the head and tail model much worse (0.891 to 0.773, F1 only 0.55). The middle parts of texts seem to be similar to fusion for the model. That is why human texts, of fusion texts, look mixed. For the head model, windows helped (0.845 to 0.877).
- The perplexity and style features alone were weak (0.813), worse than TF‑IDF. They only help within the metamodel.
- An earlier version of the metamodel used window predictions from both encoders. Did not include the normal mDeBERTa model.

## 4. Final model
The final model is a linear regression metamodel that uses TF‑IDF, XLM‑R and mDeBERTa (each with head and tail and with windows), plus the perplexity model and the style LightGBM model. The final model is trained on ten thousand validation texts. The final model uses class shifts: human 0, ai +0.55, fusion +0.05. On test, the final model predicts fifty‑one percent ai, while on validation the final model predicts forty‑two percent ai.

How to run:
1. Kaggle: hw3_Botsko.ipynb, add the competition data, turn on GPU T4 x2 and internet and press Run All. It takes four point eight hours and writes submission.csv.
2. Results: every model saves its predictions to the ai‑hw3 folder. If you add the output of a run as input, these are reused and the run takes about fifty minutes.
3. If you want to run it or with Colab, put the data in the data folder. SMOKE = True runs a test on tiny samples.