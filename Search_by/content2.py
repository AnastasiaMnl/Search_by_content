import pandas as pd
from datasketch import MinHash, MinHashLSHForest

operation = "get_spam_reports"
cost = 8
tolerance = 0
num_results = 5
num_perm=512

# Load the CSV file
file_name = "qws2_full.csv"
df = pd.read_csv(file_name)
df.columns = df.columns.str.strip().str.lower()

# Convert text into character n-grams (shingles)
def get_ngrams(text, n=4):
    text = text.lower().strip().replace("_", "")
    return {text[i:i+n] for i in range(len(text) - n + 1)}
 
# Create a MinHash signature from text
def minhash_signature(text, num_perm=num_perm):
    shingles = get_ngrams(text)
    m = MinHash(num_perm=num_perm)
    for shingle in shingles:
        m.update(shingle.encode('utf8'))
    return m

# Build the LSH Forest index for fast similarity search
def build_forest(df, num_perm=num_perm):
    forest = MinHashLSHForest(num_perm=num_perm)
    
    # Add each MinHash to the forest
    for idx, m in df['minhash'].items():
        forest.add(str(idx), m)
    
    # Build the index 
    forest.index()
    
    return forest

# Recommend similar operations using LSH Forest
def recommend_operations(df, forest, query_operation, cost, num_results=num_results, tolerance=tolerance, num_perm=num_perm):
    query_minhash = minhash_signature(query_operation, num_perm)

    # Query the forest to get IDs of similar items
    result_ids = forest.query(query_minhash, 500)  # Get top 50 candidates first

    # Filter those by cost difference and sort by similarity
    similarities = []
    for id_str in result_ids:
        idx = int(id_str)
        row = df.loc[idx]
        if abs(row['cost'] - cost) <= tolerance:
            sim = query_minhash.jaccard(row['minhash'])
            similarities.append((idx, sim))

    # Sort by similarity in descending order and keep the top N
    similarities.sort(key=lambda x: -x[1])
    top_matches = similarities[:num_results]

    # Print the recommended operations
    print(f"\nTop {len(top_matches)} recommended operations for '{query_operation}' with cost ≈ {cost}:")
    for idx, sim in top_matches:
        name = df.loc[idx, 'service name'] if pd.notnull(df.loc[idx, 'service name']) else f"Service#{idx}"
        op = df.loc[idx, 'operations']
        c = df.loc[idx, 'cost']
        print(f"- {name} | Operation: {op} | Cost: {c} | Similarity: {sim:.2f}")

    return top_matches

if __name__ == "__main__":
    # Generate MinHash signatures for all operations
    df['minhash'] = df['operations'].fillna("unknown").apply(lambda x: minhash_signature(x, num_perm=num_perm))

    # Build the LSH Forest from all operation signatures
    forest = build_forest(df, num_perm=num_perm)

    # Recommend similar operations based on name and cost
    recommend_operations(df, forest, operation, cost, num_results, tolerance, num_perm=num_perm)
