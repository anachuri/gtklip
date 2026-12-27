#pragma once

#include "common.h"
#include "indexer/db.h"

/* Approximate nearest neighbor search over frame embeddings using an IVF
   (inverted file) index: k-means centroids partition the embedding space and
   each frame is assigned to its nearest cell. The index lives in SQLite
   (ivf_centroids / ivf_cells) and is rebuilt lazily when frames change.

   Everything here is best-effort: when the index does not apply or cannot be
   built, functions return NULL and the caller must fall back to the exact
   scan. */

/* Candidate embeddings for query_embed (GTKLIP_EMBED_DIM floats), drawn only
   from the cells nearest to the query. The array does not own the rows: free
   each with gtklip_embedding_free and the array with g_ptr_array_free(rows,
   TRUE). Returns NULL when ANN cannot answer. */
GPtrArray *ivf_candidates(GtklipDb *db, const float *query_embed);

/* Forces an IVF rebuild over the current frames. Exposed for tests. */
gboolean ivf_rebuild(GtklipDb *db, GError **error);
