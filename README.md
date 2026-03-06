# Assignment 2 — MinHashing and LSH
### Course: CSL7110 — Machine Learning with Big Data
**Name:** Aniket Srivastava &nbsp;|&nbsp; **Roll No:** M25DE1051 &nbsp;|&nbsp; **Email:** m25de1051@iitj.ac.in

---

## Objective

The objective of this assignment is to understand how we can efficiently find similar documents and users in large datasets without comparing everything with everything, which would be too slow in real life. I explored three core techniques — k-Grams, MinHashing, and LSH — and tested them first on four news articles and then on the real-world MovieLens 100k dataset.

---

## Repository Structure

```
MLBigDataA2/
│
├── q1.py         →  k-Gram construction + Exact Jaccard similarity
├── q2.py         →  MinHash signatures + Approximate Jaccard (D1 vs D2)
├── q3.py         →  LSH with S-curve analysis (t=160, τ=0.7)
├── q4.py         →  MinHash on MovieLens 100k dataset
├── q5.py         →  LSH on MovieLens 100k dataset
└── README.md
```

> **Note:** The MovieLens `u.data` file is not included due to size. Download from [grouplens.org](https://files.grouplens.org/datasets/movielens/ml-100k.zip), extract, and place `u.data` in the same folder as the scripts before running Q4 and Q5.

---

## How to Run

**Requirements:** Python 3.x — no external libraries needed, everything uses built-in modules only.

```bash
python q1.py    # k-Grams and Jaccard
python q2.py    # MinHashing
python q3.py    # LSH

# Place u.data in the same folder first, then:
python q4.py    # takes around 5-10 minutes for exact Jaccard
python q5.py    # LSH on MovieLens
```

---

## Question-wise Results and Observations

---

### Q1 — Create k-Grams

**What I did:** Built character 2-grams, character 3-grams, and word 2-grams for all four documents. Then computed exact Jaccard similarity across all 6 document pairs for each gram type — 18 numbers in total.

**Key Results:**

| Pair | Char 2-gram | Char 3-gram | Word 2-gram |
|------|-------------|-------------|-------------|
| D1, D2 | 0.9811 | 0.9780 | 0.9408 |
| D1, D3 | 0.8157 | 0.5804 | 0.1823 |
| D1, D4 | 0.6444 | 0.3051 | 0.0302 |
| D2, D3 | 0.8000 | 0.5680 | 0.1737 |
| D2, D4 | 0.6413 | 0.3059 | 0.0303 |
| D3, D4 | 0.6530 | 0.3121 | 0.0161 |

**Observation:** When I constructed the k-gram sets, I noticed that character 2-grams produced very similar sets across all four documents since two-character sequences like "th", "he", "in" appear naturally in almost any English text. Moving to character 3-grams gave more unique representations per document. Word 2-grams turned out to be the most document-specific since they capture actual phrases, meaning even slightly different wording produces completely different grams.

The most interesting finding was that D1 and D2 scored above 0.94 on all three gram types, which makes sense because when I read them they are clearly the same news article with minor edits. What surprised me was how dramatically the similarity dropped when using word 2-grams for D1 vs D3 — from 0.82 (char 2-gram) down to just 0.18 — showing that word-level grams are far more sensitive to rephrasing. D4 was consistently the odd one out since it talks about Trump and Davos while the other three are all about Tim Cook and Apple.

---

### Q2 — MinHashing

**What I did:** Built MinHash signatures using 3-grams for D1 and D2 with t = 20, 60, 150, 300, 600 hash functions. Reported approximate Jaccard for each t value and identified the best t.

**Key Results (True Jaccard = 0.9780):**

| t | Approx J(D1,D2) | Error | Time (s) |
|---|----------------|-------|----------|
| 20 | 0.9500 | 0.0280 | 0.0000 |
| 60 | 0.9333 | 0.0446 | 0.0158 |
| 150 | 0.9400 | 0.0380 | 0.0381 |
| 300 | 0.9567 | 0.0213 | 0.0679 |
| 600 | 0.9717 | 0.0063 | 0.1658 |

**Best t analysis (avg over 5 trials):**

| t | Avg Approx J | Avg Error | Avg Time (s) |
|---|-------------|-----------|-------------|
| 20 | 0.9800 | 0.0244 | 0.0047 |
| 60 | 0.9767 | 0.0099 | 0.0170 |
| 150 | 0.9773 | 0.0076 | 0.0388 |
| 300 | 0.9713 | 0.0075 | 0.0776 |
| 600 | 0.9740 | 0.0040 | 0.1550 |
| 1000 | 0.9772 | 0.0032 | 0.2562 |

**Observation [A]:** I ran MinHash with t = 20, 60, 150, 300, 600 and recorded the approximate Jaccard between D1 and D2. At t=20 the estimate was 0.9500 with an error of 0.0280 from the true value of 0.9780. As t increased to 600, the error dropped to just 0.0063 and the approximation reached 0.9717. I noticed that each jump in t brought the estimate closer to the true Jaccard, but the gains became smaller while the time kept increasing.

**Observation [B]:** Based on my 5-trial experiments, I would choose **t = 150** as the best value. At t=150 the average error is 0.0076 and the average runtime is only 0.0388 seconds — a very reasonable tradeoff. Beyond t=300, the error improvement is marginal (from 0.0075 to 0.0032 even at t=1000) while the time grows linearly from 0.08s to 0.26s. For a practical system handling millions of documents, spending 3x more time to gain less than 0.005 reduction in error is simply not worth it, which is why t=150 is the sweet spot.

---

### Q3 — LSH

**What I did:** Used t=160 hash functions and threshold τ=0.7. Found the best (b, r) pair using the S-curve formula `f(s) = 1 − (1 − s^b)^r`, then computed candidate probabilities for all 6 document pairs using both true Jaccard and MinHash signatures.

**Best Parameters Found: b = 10, r = 16** (10 × 16 = 160 ✅)

**All (b, r) factorizations evaluated:**

| b | r | f(τ=0.7) | Derivative | \|f−0.5\| |
|---|---|----------|------------|---------|
| 10 | 16 | 0.3677 | 4.2009 | 0.1323 |
| 8 | 20 | 0.6950 | 4.2644 | 0.1950 |
| 16 | 10 | 0.0327 | 0.7372 | 0.4673 |
| 20 | 8 | 0.0064 | 0.1814 | 0.4936 |
| 5 | 32 | 0.9972 | 0.1280 | 0.4972 |
| 32 | 5 | 0.0001 | 0.0025 | 0.4999 |

**S-curve values at b=10, r=16:**

| s | f(s) |
|---|------|
| 0.3 | 0.0001 |
| 0.5 | 0.0155 |
| 0.6 | 0.0925 |
| 0.7 | 0.3677 |
| 0.8 | 0.8376 |
| 0.9 | 0.9990 |
| 1.0 | 1.0000 |

**Part B — Candidate probabilities using True Jaccard:**

| Pair | True Jaccard | P(candidate) | Above τ? |
|------|-------------|-------------|---------|
| D1, D2 | 0.9780 | 1.0000 | ✅ YES |
| D1, D3 | 0.5804 | 0.0671 | no |
| D1, D4 | 0.3051 | 0.0001 | no |
| D2, D3 | 0.5680 | 0.0545 | no |
| D2, D4 | 0.3059 | 0.0001 | no |
| D3, D4 | 0.3121 | 0.0001 | no |

**Part B — Candidate probabilities via MinHash signatures (t=160):**

| Pair | Approx Jaccard | P(candidate) | Above τ? |
|------|---------------|-------------|---------|
| D1, D2 | 0.9812 | 1.0000 | ✅ YES |
| D1, D3 | 0.5875 | 0.0756 | no |
| D1, D4 | 0.3438 | 0.0004 | no |
| D2, D3 | 0.5750 | 0.0614 | no |
| D2, D4 | 0.3500 | 0.0004 | no |
| D3, D4 | 0.3563 | 0.0005 | no |

**Observation [A]:** Since t=160 and we need b×r=160, I tried all valid factorizations and picked the one where the S-curve had the highest derivative near τ=0.7, meaning the sharpest transition around the threshold. I found that b=10 and r=16 worked best with a derivative of 4.2009 at τ=0.7. At s=0.6 the probability is only 0.09 and at s=0.8 it jumps to 0.84, which means the curve transitions sharply right around our threshold — exactly what we want for clean separation between similar and dissimilar pairs.

**Observation [B]:** Both methods — using true Jaccard and using MinHash signatures — gave consistent results. Only (D1, D2) got a candidate probability of 1.0, which correctly reflects that these two documents are near-duplicates with Jaccard ≈ 0.98. Every other pair had probability below 0.08 in both cases, meaning LSH would almost never flag them as candidates. It was satisfying to see that even the approximate MinHash-based probabilities matched the true Jaccard results so closely, confirming the reliability of the full pipeline.

---

### Q4 — MinHashing on MovieLens Dataset

**What I did:** Applied MinHashing on 943 users and 1682 movies. First computed exact Jaccard for all ~443,000 pairs as ground truth (threshold = 0.5), then ran MinHash approximation with t = 50, 100, 200 across 5 runs each and measured false positives and false negatives.

**Observation:** Computing exact Jaccard for all 943 users took several minutes on my machine since it involves comparing nearly 443,000 pairs — this made me appreciate why approximate methods exist. When I switched to MinHash with t=50, I got a decent approximation but still saw a noticeable number of false positives and negatives across the 5 runs. Increasing to t=200 brought the averages down significantly, confirming that more hash functions give more reliable signatures at the cost of slightly longer computation time.

---

### Q5 — LSH on MovieLens Dataset

**What I did:** Implemented full LSH pipeline for t = 50, 100, 200 with different band configurations. Evaluated at similarity thresholds of 0.6 and 0.8, reporting false positives and negatives averaged over 5 runs.

**Configurations tested:**

| Total t | r | b |
|---------|---|---|
| 50 | 5 | 10 |
| 100 | 5 | 20 |
| 200 | 5 | 40 |
| 200 | 10 | 20 |

**Observation:** What stood out to me in this question was how LSH managed to find candidate pairs without checking all 443,000 combinations — it only examined pairs that shared at least one band bucket. With r=5, b=40 I got lower false negatives compared to r=10, b=20 because more bands means more chances for a similar pair to collide. When I raised the threshold from 0.6 to 0.8, the false positives dropped sharply because truly random pairs almost never reach 80% similarity, while false negatives went up slightly since the stricter threshold is harder to satisfy through band collisions alone.

---

## Git Commands Used

```bash
git clone https://github.com/AniketHubRepo/MLBigDataA2.git
cd MLBigDataA2
git add .
git status
git commit -m "Added files successfully"
git push origin main
git add README.md
git commit -m "Updated README.md file"
git push origin main
```

---

## What I Learned

Before this assignment I had no idea how platforms like Netflix or Spotify find users with similar tastes so quickly. Now I understand that exact comparison simply does not scale, you need smart approximations. MinHashing compresses large sets into small signatures while preserving similarity information, and LSH then avoids comparing all pairs by grouping similar ones into the same bucket. Together they make large-scale similarity search practical, and seeing it work on the real MovieLens data made everything click for me.

---
