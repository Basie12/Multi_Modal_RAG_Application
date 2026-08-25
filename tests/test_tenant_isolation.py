"""The cross-tenant leak test.

Provisions Tenant A and Tenant B with overlapping boilerplate, identical
vendor names, and adjacent incident IDs, then asserts B's queries return
zero A-owned chunk IDs across the dense, sparse, fused, reranked, and
cached paths. Runs on every PR touching retrieval.
"""
