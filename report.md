---

title: Homework 4

author: Botsko Arsen

course: Artificial Intelligence · UCU

date: 2026-12-11

---

## 1. Task and data
I used two models with 4 billion parameters: Gemma3-4B and MamayLM, which is basically Gemma3-4B further trained on Ukrainian. Everything ran on Kaggle with two T4 GPUs, and generation used vLLM.

Train set has 1526 problems in 29 skills, such as decimal subtraction, unit conversion, fraction reduction and rounding. The test set has 3561 problems. Most answers are whole numbers: 1366 integers, 136 decimals and 24 fractions. 

For validation I took 25 percent of each skill, which gives 382 problems. The other 1144 problems (the fit set) were used for examples and for training.

## 2. Exact calculator and answer reading

Models make arithmetic mistakes, so in most strategies the model writes a short Python program and I run it. Before running, the program is changed so that every division gives an exact fraction and rounding follows the school rule (5 always rounds up). This removes float errors, so 926 divided by 1000 becomes exactly 463/500.

For text answers I take the number after word "Відповідь". Numbers with spaces inside, like 1 220, are read correctly. When the model gives several answers, the most common one wins.

## 3. Prompting strategies

I compared five ways of asking:

1. Direct: give only the answer.
2. Chain of thought: solve step by step, then give the answer.
3. Few shot: four solved problems of the same skill are shown first.
4. Program: write a Python program that computes the answer.
5. Program with voting: five programs are sampled at temperature 0.7 and the most common answer is taken.

| Strategy | Gemma | MamayLM |
|---|---|---|
| Direct | 0.665 | 0.715 |
| Chain of thought | 0.866 | 0.843 |
| Few shot | 0.869 | 0.830 |
| Program | 0.932 | 0.969 |
| Program with voting | 0.961 | 0.948 |

Programs work best because the calculator does the arithmetic and the model only has to plan the solution. Voting helps Gemma but not MamayLM.

## 4. Self-taught programs

The train set has answers but no programs, so I let the models write their own. Each model wrote three programs for every fit problem, and I kept those that gave the right answer. A program was thrown away if it simply contained the answer as a number. Correct programs were found for 98.5 percent of fit problems. For the 17 problems that failed, mostly mass units and fractions, I added the hints from the train set, and that fixed 14 of them.

I then used these programs as examples in the prompt:

1. Fixed examples: up to three solved programs from the same skill. MamayLM reached 0.976, and 0.982 with voting.
2. Similar examples: the three most similar solved problems, found by character TF-IDF with a bonus for the same skill. MamayLM reached 0.995 with a single answer. This was the best setup without any training.

## 5. New problems for checking

Validation has only 382 problems, so a score of 0.99 or 1.0 gives not much info. So i decided that to get more test data it will be good to make new problems from solved ones. I replaced the numbers in a problem and in its correct programs, ran the programs again and kept the problem only if at least two programs agreed on the new answer and the answer type stayed the same. This gave 2887 new problems: 621 for checking and 2190 for training.

## 6. Fine-tuning

I fine-tuned both models with LoRA (rank 16) on 2256 correct programs for 1141 fit problems. All of these programs were written by the models themselves. Only 0.7 percent of the weights are trained. Training took one epoch with learning rate 0.0002.

Here is the link to it on HuggingFace: https://huggingface.co/Starezax/mamaylm-4b-ua-school-math-pot-lora

After a first check on the new problems, two skills were still weak: powers and rounding. For a second round I added more new problems from those skills, plus 500 from others, for 2939 programs in total. On the new problems all fine-tuned models scored about 0.99, and powers (0.87) and rounding (0.90) stayed the weakest.

## 7. Checking programs on sibling problems

Many problems in the train set share the same text with different numbers. I moved each correct program onto its siblings and checked whether it still gave the right answer. Only 3147 of 5451 correct programs passed. The rest were right by luck, for example they cut off digits where they should have rounded. I made a cleaner check set of 554 new problems using only programs that passed, and put the best checked program into each example in the prompt.

## 8. Results

| Setup | Validation | Clean new problems |
|---|---|---|
| MamayLM, direct answer | 0.715 | |
| MamayLM, program | 0.969 | |
| MamayLM, similar examples | 0.995 | |
| Fine-tuned Gemma, program with voting | 0.987 | |
| Fine-tuned MamayLM, program with voting | 0.992 | |
| Fine-tuned MamayLM, similar examples with voting | 0.997 | 1.000 |
| Fine-tuned MamayLM, checked examples with voting | 1.000 | 1.000 |
| Final: both example sets + number check | 1.000 | 1.000 |

The final submission uses fine-tuned MamayLM with votes from both example sets (checked examples and examples with different numbers) and the number check.

## 9. Errors

Mass units and fraction reduction were the hardest skills. Chain of thought made 49 mistakes on validation that are not in the list of typical errors given with the data. With programs this dropped to 13, and the fine-tuned MamayLM had only 3 left.

The fine-tuned Gemma still mixes up 10, 100 and 1000 in unit conversion. For example, it turned 56 tonnes into 5600 kilograms instead of 56000, and 21 tonnes into 21/100 centners instead of 210. Once it also found 6 as the largest common divisor of 72 and 132, where the right answer is 12.

## 10. Conclusions

The biggest gain came from letting the model write programs and running them on an exact calculator, which moved accuracy from about 0.7 to about 0.95. Similar solved problems as examples pushed it to 0.995 without any training. Fine-tuning on the models' own correct programs and keeping only programs that also work on sibling problems closed the remaining gap. Gemma and MamayLM were close: Gemma was slightly better with chain of thought, few shot and voting over plain programs, while MamayLM was better with single programs and with solved examples in the prompt, so I used MamayLM for the final answer.
