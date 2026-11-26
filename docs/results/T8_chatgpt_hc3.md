# T8: frozen detector on real ChatGPT text (HC3 `chatgpt_answers`)

> **Caveat:** HC3 is ChatGPT (GPT-3.5, early 2023), not today's models. This is a check on one real, widely used chatbot, not a claim about current frontier models.

English HC3 domains (reddit_eli5, open_qa, wiki_csai, medicine, finance); only `chatgpt_answers`, 40-300 words (25868 qualifying answers); sampled 600 (max 600), stratified by domain, seed 20260924. None of these are in our corpus. Each answer is scored through the same path as the web app (clean_text, whitespace collapse, frozen fuser, temperature, per-bucket tau). Nothing is refit. Cells are `rate [95% Wilson lo, hi] (count)`; HUMAN here is a **false clear** (ChatGPT text called human). Reproduce: `python -m experiments.exp15_chatgpt_hc3 --config configs/models_norm.yaml`. Source: `T8_chatgpt_hc3.csv`.

| slice | n | MACHINE a=0.05 | MACHINE a=0.01 | ABSTAIN a=0.05 | ABSTAIN a=0.01 | HUMAN a=0.05 | HUMAN a=0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 600 | 16.8% [14, 20] (101) | 5.2% [4, 7] (31) | 82.8% [80, 86] (497) | 94.5% [92, 96] (567) | 0.3% [0, 1] (2) | 0.3% [0, 1] (2) |
| length_bin: 40-99 | 60 | 16.7% [9, 28] (10) | 3.3% [1, 11] (2) | 80.0% [68, 88] (48) | 93.3% [84, 97] (56) | 3.3% [1, 11] (2) | 3.3% [1, 11] (2) |
| length_bin: 100-199 | 354 | 18.1% [14, 22] (64) | 6.5% [4, 10] (23) | 81.9% [78, 86] (290) | 93.5% [90, 96] (331) | 0.0% [0, 1] (0) | 0.0% [0, 1] (0) |
| length_bin: 200-300 | 186 | 14.5% [10, 20] (27) | 3.2% [1, 7] (6) | 85.5% [80, 90] (159) | 96.8% [93, 99] (180) | 0.0% [0, 2] (0) | 0.0% [0, 2] (0) |
| domain: reddit_eli5 | 379 | 17.9% [14, 22] (68) | 5.8% [4, 9] (22) | 82.1% [78, 86] (311) | 94.2% [91, 96] (357) | 0.0% [0, 1] (0) | 0.0% [0, 1] (0) |
| domain: open_qa | 77 | 13.0% [7, 22] (10) | 2.6% [1, 9] (2) | 87.0% [78, 93] (67) | 97.4% [91, 99] (75) | 0.0% [0, 5] (0) | 0.0% [0, 5] (0) |
| domain: wiki_csai | 19 | 21.1% [9, 43] (4) | 5.3% [1, 25] (1) | 78.9% [57, 91] (15) | 94.7% [75, 99] (18) | 0.0% [0, 17] (0) | 0.0% [0, 17] (0) |
| domain: medicine | 29 | 6.9% [2, 22] (2) | 0.0% [0, 12] (0) | 93.1% [78, 98] (27) | 100.0% [88, 100] (29) | 0.0% [0, 12] (0) | 0.0% [0, 12] (0) |
| domain: finance | 96 | 17.7% [11, 27] (17) | 6.2% [3, 13] (6) | 80.2% [71, 87] (77) | 91.7% [84, 96] (88) | 2.1% [1, 7] (2) | 2.1% [1, 7] (2) |

**Bucket routing:** en 600 (100.0%). en share 95% CI [99.4, 100.0].

**Human false-positive rate (reused from T5, en test split, not re-measured):** alpha 0.05: 5.2% (n=402); alpha 0.01: 1.0% (n=402).
