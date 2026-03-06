import random
import time

def load_doc(path):
    with open(path, 'r') as f:
        return f.read().strip()

docs = {
    'D1': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D1.txt'),
    'D2': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D2.txt'),
    'D3': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D3.txt'),
    'D4': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D4.txt'),
}

def char_kgrams(text, k):
    return set(text[i:i+k] for i in range(len(text) - k + 1))

def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0

# True Jaccard (3-gram) for reference
g3 = {n: char_kgrams(docs[n], 3) for n in docs}
true_j_D1_D2 = jaccard(g3['D1'], g3['D2'])

print("=" * 60)
print("QUESTION 2: MIN-HASHING")
print("=" * 60)
print(f"\nTrue Jaccard(D1,D2) using char 3-grams = {true_j_D1_D2:.4f}\n")

# MinHash implementation are below:
M = 100003   # large prime > 10,000

def get_hash_params(t, seed=42):
    """Generate t (a, b) pairs for universal hashing h(x) = (a*x + b) % M."""
    rng = random.Random(seed)
    params = []
    for _ in range(t):
        a = rng.randint(1, M - 1)
        b = rng.randint(0, M - 1)
        params.append((a, b))
    return params

def minhash_signature(shingles, hash_params):
    shingle_ints = [hash(s) for s in shingles]
    sig = []
    for a, b in hash_params:
        min_val = min((a * x + b) % M for x in shingle_ints)
        sig.append(min_val)
    return sig

def approx_jaccard(sig_a, sig_b):
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)

# Part A Coding: t = 20, 60, 150, 300, 600 for D1 vs D2 
print("--- Part A: Approximate Jaccard(D1, D2) for various t ---\n")
t_values = [20, 60, 150, 300, 600]

shingles_D1 = g3['D1']
shingles_D2 = g3['D2']

print(f"{'t':<8} {'Approx J(D1,D2)':<20} {'Error':<15} {'Time(s)'}")
print("-" * 55)
for t in t_values:
    start = time.time()
    params = get_hash_params(t)
    sig1 = minhash_signature(shingles_D1, params)
    sig2 = minhash_signature(shingles_D2, params)
    aj = approx_jaccard(sig1, sig2)
    elapsed = time.time() - start
    error = abs(aj - true_j_D1_D2)
    print(f"{t:<8} {aj:<20.4f} {error:<15.4f} {elapsed:.4f}")

# Part B Coding: Best value of t
print("\n--- Part B: Finding best t (accuracy vs time) ---\n")
print("Running 5 trials each for t in [20, 60, 150, 300, 600, 1000]...\n")

extended_t = [20, 60, 150, 300, 600, 1000]
print(f"{'t':<8} {'Avg Approx J':<18} {'Avg Error':<15} {'Avg Time(s)'}")
print("-" * 55)
for t in extended_t:
    errors, times, approxs = [], [], []
    for seed in range(5):
        start = time.time()
        params = get_hash_params(t, seed=seed)
        sig1 = minhash_signature(shingles_D1, params)
        sig2 = minhash_signature(shingles_D2, params)
        aj = approx_jaccard(sig1, sig2)
        elapsed = time.time() - start
        errors.append(abs(aj - true_j_D1_D2))
        times.append(elapsed)
        approxs.append(aj)
    print(f"{t:<8} {sum(approxs)/5:<18.4f} {sum(errors)/5:<15.4f} {sum(times)/5:.4f}")

print("""
Observation is:
- t=150 gives a good balance: error < 0.02 with reasonable speed.
- Beyond t=300 the error improvement is marginal while time grows linearly.
- Recommended value: t = 150-300.
""")
