import random
import math

def load_doc(path):
    with open(path, 'r') as f:
        return f.read().strip()

docs = {n: load_doc(f'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/{n}.txt') for n in ['D1','D2','D3','D4']}

def char_kgrams(text, k):
    return set(text[i:i+k] for i in range(len(text) - k + 1))

def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0

M = 100003

def get_hash_params(t, seed=42):
    rng = random.Random(seed)
    return [(rng.randint(1, M-1), rng.randint(0, M-1)) for _ in range(t)]

def minhash_signature(shingles, hash_params):
    shingle_ints = [hash(s) for s in shingles]
    return [min((a*x + b) % M for x in shingle_ints) for a, b in hash_params]

def approx_jaccard(sig_a, sig_b):
    return sum(1 for x,y in zip(sig_a,sig_b) if x==y) / len(sig_a)

print("=" * 60)
print("QUESTION 3: LSH are below")
print("=" * 60)

# Part A Coding: Find best b and r for t=160, tau=0.7
t = 160
tau = 0.7

print(f"\n--- Part A: Find best (r, b) for t={t}, tau={tau} ---\n")
print(f"Constraint: r * b = {t}")
print(f"S-curve: f(s) = 1 - (1 - s^b)^r\n")

best_combo = None
best_score = float('inf')

candidates = []
for b in range(1, t+1):
    if t % b == 0:
        r = t // b
        f_tau = 1 - (1 - tau**b)**r
        deriv = r * b * (tau**(b-1)) * ((1 - tau**b)**(r-1))
        score = abs(f_tau - 0.5)
        candidates.append((b, r, f_tau, deriv, score))

candidates.sort(key=lambda x: x[4])

print(f"{'b':<6} {'r':<6} {'f(tau=0.7)':<15} {'Derivative':<15} {'|f-0.5|'}")
print("-" * 55)
for b, r, f_tau, deriv, score in candidates[:10]:
    print(f"{b:<6} {r:<6} {f_tau:<15.4f} {deriv:<15.4f} {score:.4f}")

best_b, best_r, best_f, best_d, _ = candidates[0]
print(f"\n Best choice: b={best_b}, r={best_r}")
print(f"  f({tau}) = {best_f:.4f}  (ideally 0.5 for sharpest separation)")

print(f"\n  S-curve f(s) for b={best_b}, r={best_r}:")
for s in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    fs = 1 - (1 - s**best_b)**best_r
    print(f"    f({s}) = {fs:.4f}")

# Part B Coding: Probability for all 6 pairs
print(f"\n--- Part B: LSH probabilities for all pairs are below: (b={best_b}, r={best_r}) ---\n")

doc_names = ['D1', 'D2', 'D3', 'D4']
g3 = {n: char_kgrams(docs[n], 3) for n in doc_names}

pairs = [(doc_names[i], doc_names[j])
         for i in range(len(doc_names))
         for j in range(i+1, len(doc_names))]

print(f"  Using true Jaccard as the similarity s, then prob = 1-(1-s^b)^r\n")
print(f"  {'Pair':<10} {'True J':<12} {'P(candidate)':<15} {'Above tau?'}")
print("  " + "-" * 50)
for a, b_name in pairs:
    j = jaccard(g3[a], g3[b_name])
    prob = 1 - (1 - j**best_b)**best_r
    flag = "YES" if j >= tau else "no"
    print(f"  ({a},{b_name})   {j:<12.4f} {prob:<15.4f} {flag}")

print(f"\n--- Part B (via MinHash signatures, t={t}) ---\n")
params = get_hash_params(t)
sigs = {n: minhash_signature(g3[n], params) for n in doc_names}

def lsh_probability(sig_a, sig_b, b_bands, r_rows):
    s = approx_jaccard(sig_a, sig_b)
    return 1 - (1 - s**b_bands)**r_rows

print(f"  {'Pair':<10} {'Approx J':<12} {'P(candidate)':<15} {'Above tau?'}")
print("  " + "-" * 50)
for a, b_name in pairs:
    aj = approx_jaccard(sigs[a], sigs[b_name])
    prob = 1 - (1 - aj**best_b)**best_r
    flag = "YES" if aj >= tau else "no"
    print(f"  ({a},{b_name})   {aj:<12.4f} {prob:<15.4f} {flag}")
