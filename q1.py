import os

# Loading documents
def load_doc(path):
    with open(path, 'r') as f:
        return f.read().strip()

docs = {
    'D1': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D1.txt'),
    'D2': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D2.txt'),
    'D3': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D3.txt'),
    'D4': load_doc(r'D:/B DRIVE/AniketPersonalFiles/IITJ Program/IITJ Docs/Notes/Semester - 2/ML/Assignment2/M25DE1051_ML_Assign2/minhash/D4.txt'),
}

print("=" * 60)
print("QUESTION 1: k-GRAMS AND JACCARD SIMILARITY")
print("=" * 60)

# ── k-Gram builders ──────────────────────────────────────────────────────────
def char_kgrams(text, k):
    """Character-level k-grams (unique)."""
    return set(text[i:i+k] for i in range(len(text) - k + 1))

def word_kgrams(text, k):
    """Word-level k-grams (unique)."""
    words = text.split()
    return set(tuple(words[i:i+k]) for i in range(len(words) - k + 1))

def jaccard(set_a, set_b):
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0

# k-gram sets for every document are:
print("\n--- Part A: k-gram sets ---\n")
for name, text in docs.items():
    cg2 = char_kgrams(text, 2)
    cg3 = char_kgrams(text, 3)
    wg2 = word_kgrams(text, 2)
    print(f"{name}:")
    print(f"  Char 2-grams : {len(cg2)} unique grams")
    print(f"  Char 3-grams : {len(cg3)} unique grams")
    print(f"  Word 2-grams : {len(wg2)} unique grams")

# Jaccard for all pairs × all gram types are listed below:
print("\n--- Part B: Jaccard Similarities (3 types × 6 pairs = 18 numbers) ---\n")

doc_names = ['D1', 'D2', 'D3', 'D4']
pairs = [(doc_names[i], doc_names[j])
         for i in range(len(doc_names))
         for j in range(i+1, len(doc_names))]

gram_types = {
    'Char 2-gram': lambda t: char_kgrams(t, 2),
    'Char 3-gram': lambda t: char_kgrams(t, 3),
    'Word 2-gram': lambda t: word_kgrams(t, 2),
}

results = {}
for gtype, gfunc in gram_types.items():
    print(f"  [{gtype}]")
    grams = {n: gfunc(docs[n]) for n in doc_names}
    for a, b in pairs:
        j = jaccard(grams[a], grams[b])
        results[(gtype, a, b)] = j
        print(f"    J({a},{b}) = {j:.4f}")
    print()

print("\nSummary Table:")
header = f"{'Pair':<10}" + "".join(f"{gt:<15}" for gt in gram_types)
print(header)
print("-" * (10 + 15 * len(gram_types)))
for a, b in pairs:
    row = f"({a},{b})   "
    for gt in gram_types:
        row += f"{results[(gt,a,b)]:<15.4f}"
    print(row)