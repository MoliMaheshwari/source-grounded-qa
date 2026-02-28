def recall_at_k(results, relevant_doc_id, k):
    top_k = results[:k]
    for r in top_k:
        if r["doc_id"] == relevant_doc_id:
            return 1
    return 0

def mean_reciprocal_rank(results, relevant_doc_id):
    for idx, r in enumerate(results):
        if r["doc_id"] == relevant_doc_id:
            return 1.0 / (idx + 1)
    return 0.0
