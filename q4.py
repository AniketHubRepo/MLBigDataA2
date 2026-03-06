import random
import time
from collections import defaultdict

def load_movielens(filepath='D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/dataset/ml-100k/u.data'):
    user_movies = defaultdict(set)
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            user_id = int(parts[0])
            movie_id = int(parts[1])
            user_movies[user_id].add(movie_id)
    return user_movies

def jaccard(a, b):
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0

def exact_jaccard_pairs(user_movies, threshold=0.5):
    users = sorted(user_movies.keys())
    similar_pairs = []
    for i in range(len(users)):
        for j in range(i+1, len(users)):
            u, v = users[i], users[j]
            j_sim = jaccard(user_movies[u], user_movies[v])
            if j_sim >= threshold:
                similar_pairs.append((u, v, j_sim))
    return similar_pairs

M = 100003 

def get_hash_params(t, seed=42):
    rng = random.Random(seed)
    return [(rng.randint(1, M-1), rng.randint(0, M-1)) for _ in range(t)]

def minhash_all_users(user_movies, hash_params):
    sigs = {}
    for user, movies in user_movies.items():
        sig = []
        for a, b in hash_params:
            min_val = min((a * m + b) % M for m in movies) if movies else M
            sig.append(min_val)
        sigs[user] = sig
    return sigs

def approx_jaccard_sig(sig_a, sig_b):
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)

def approx_jaccard_pairs(sigs, threshold=0.5):
    users = sorted(sigs.keys())
    similar_pairs = []
    for i in range(len(users)):
        for j in range(i+1, len(users)):
            u, v = users[i], users[j]
            aj = approx_jaccard_sig(sigs[u], sigs[v])
            if aj >= threshold:
                similar_pairs.append((u, v, aj))
    return similar_pairs

def false_pos_neg(exact_set, approx_set):
    fp = len(approx_set - exact_set)
    fn = len(exact_set - approx_set)
    return fp, fn

if __name__ == '__main__':
    print("=" * 65)
    print("QUESTION 4: MIN-HASHING ON MOVIELENS DATASET are below:")
    print("=" * 65)

    print("\nLoading MovieLens data .....!!")
    user_movies = load_movielens('D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/dataset/ml-100k/u.data')
    print(f"  Users: {len(user_movies)}, Movies rated (unique per user)")

    print("\nComputing EXACT Jaccard similarity are below:")
    t0 = time.time()
    exact_pairs = exact_jaccard_pairs(user_movies, threshold=0.5)
    exact_set = {(u, v) for u, v, _ in exact_pairs}
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Pairs with Jaccard >= 0.5: {len(exact_pairs)}")
    print(f"\n  Top-10 most similar pairs:")
    for u, v, j in sorted(exact_pairs, key=lambda x: -x[2])[:10]:
        print(f"    User {u} & User {v}: {j:.4f}")

    # Min Hash t values computing
    t_values = [50, 100, 200]
    NUM_RUNS = 5

    for t in t_values:
        print(f"\n{'='*50}")
        print(f"  t = {t} hash functions  (avg over {NUM_RUNS} runs)")
        print(f"{'='*50}")

        fp_list, fn_list, pair_counts = [], [], []
        for run in range(NUM_RUNS):
            params = get_hash_params(t, seed=run*7+13)
            sigs = minhash_all_users(user_movies, params)
            approx_pairs = approx_jaccard_pairs(sigs, threshold=0.5)
            approx_set = {(u, v) for u, v, _ in approx_pairs}
            fp, fn = false_pos_neg(exact_set, approx_set)
            fp_list.append(fp)
            fn_list.append(fn)
            pair_counts.append(len(approx_pairs))
            print(f"    Run {run+1}: approx_pairs={len(approx_pairs)}, FP={fp}, FN={fn}")

        print(f"\n  Summary for t={t}:")
        print(f"    Avg approx pairs  : {sum(pair_counts)/NUM_RUNS:.1f}")
        print(f"    Avg False Positives: {sum(fp_list)/NUM_RUNS:.2f}")
        print(f"    Avg False Negatives: {sum(fn_list)/NUM_RUNS:.2f}")
