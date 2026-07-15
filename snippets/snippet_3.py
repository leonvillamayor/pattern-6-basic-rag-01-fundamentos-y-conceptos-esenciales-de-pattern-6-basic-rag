results = collection.query(
    query_embeddings=[query_vec],
    where={"source": "SEC", "created_at": {"$gt": 2024}},
    n_results=10,
)