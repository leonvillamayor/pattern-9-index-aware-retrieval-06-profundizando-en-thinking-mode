# Pseudocódigo
centroids = precompute_centroids(shard_embeddings, n_clusters=64)
for q in batch:
    # 1) Embed barato del query (puede ser el mismo modelo)
    # 2) Recuperar el shard cuyo centroide esté más cerca del query
    target_shard = argmin(cosine(q, c) for c in centroids)
    # 3) Reportar cobertura esperada y vecino más próximo