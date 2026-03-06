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
            user_movies[int(parts[0])].add(int(parts[1]))
    return user_movies

def jaccard(a, b):

    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0

M = 100003

def get_hash_params(t, seed=42):
    rng = random.Random(seed)
    return [(rng.randint(1, M-1), rng.randint(0, M-1)) for _ in range(t)]

def minhash_all_users(user_movies, hash_params):
    sigs = {}
    for user, movies in user_movies.items():
        sig = [min((a*m+b) % M for m in movies) if movies else M
               for a, b in hash_params]
        sigs[user] = sig
    return sigs

def exact_pairs(user_movies, threshold):
    users = sorted(user_movies.keys())
    result = set()
    for i in range(len(users)):
        for j in range(i+1, len(users)):
            u, v = users[i], users[j]
            if jaccard(user_movies[u], user_movies[v]) >= threshold:
                result.add((u, v))
    return result

def lsh_candidate_pairs(sigs, r, b):
    users = sorted(sigs.keys())
    t = r * b
    candidates = set()
    for band_idx in range(b):
        start = band_idx * r
        end = start + r
        buckets = defaultdict(list)
        for user in users:
            band_key = tuple(sigs[user][start:end])
            buckets[band_key].append(user)
        for bucket_users in buckets.values():
            if len(bucket_users) > 1:
                for i in range(len(bucket_users)):
                    for j in range(i+1, len(bucket_users)):
                        u, v = bucket_users[i], bucket_users[j]
                        if u > v:
                            u, v = v, u
                        candidates.add((u, v))
    return candidates

def fp_fn(exact_set, candidate_set):
    fp = len(candidate_set - exact_set)
    fn = len(exact_set - candidate_set)
    return fp, fn

if __name__ == '__main__':
    print("=" * 65)
    print("QUESTION 5: LSH ON MOVIELENS DATASET")
    print("=" * 65)

    print("\nLoading data...")
    user_movies = load_movielens('D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/dataset/ml-100k/u.data')
    NUM_RUNS = 5

    for threshold, label in [(0.6, ">=0.6"), (0.8, ">=0.8")]:
        print(f"\n{'#'*65}")
        print(f"  THRESHOLD = {threshold}  (finding pairs with Jaccard {label})")
        print(f"{'#'*65}")

        print(f"\n  Computing exact pairs (J {label})...")
        t0 = time.time()
        true_pairs = exact_pairs(user_movies, threshold)
        print(f"  Exact pairs: {len(true_pairs)}  (took {time.time()-t0:.1f}s)")

        configs = [
            (50,  5, 10),
            (100, 5, 20),
            (200, 5, 40),
            (200, 10, 20),
        ]

        for total_t, r, b in configs:
            print(f"\n  --- t={total_t}, r={r}, b={b} ---")
            fp_list, fn_list, cand_counts = [], [], []
            for run in range(NUM_RUNS):
                params = get_hash_params(total_t, seed=run*11+3)
                sigs = minhash_all_users(user_movies, params)
                candidates = lsh_candidate_pairs(sigs, r, b)
                fp, fn = fp_fn(true_pairs, candidates)
                fp_list.append(fp)
                fn_list.append(fn)
                cand_counts.append(len(candidates))
                print(f"    Run {run+1}: candidates={len(candidates)}, FP={fp}, FN={fn}")

            print(f"    Avg candidates  : {sum(cand_counts)/NUM_RUNS:.1f}")
            print(f"    Avg FP          : {sum(fp_list)/NUM_RUNS:.2f}")
            print(f"    Avg FN          : {sum(fn_list)/NUM_RUNS:.2f}")
            f_tau = 1 - (1 - threshold**b)**r
            print(f"    S-curve f({threshold}) = {f_tau:.4f}")
