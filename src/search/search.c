#define G_LOG_DOMAIN "gtclip"
#include "search/search.h"

#include "search/cosine_similarity.h"

void search_hit_free(SearchHit *hit) {
    if (hit == NULL) {
        return;
    }
    g_free(hit->video_path);
    g_free(hit->thumbnail_path);
    g_free(hit);
}

static int cmp_score_desc(gconstpointer a, gconstpointer b) {
    const SearchHit *ha = *(const SearchHit *const *)a;
    const SearchHit *hb = *(const SearchHit *const *)b;
    if (ha->score < hb->score) {
        return 1;
    }
    if (ha->score > hb->score) {
        return -1;
    }
    return 0;
}

GPtrArray *search_query(MclipText *text, GtclipDb *db, const char *query, int limit, GError **error) {
    if (limit <= 0) {
        limit = 48;
    }
    float query_embed[GTCLIP_EMBED_DIM];
    if (!mclip_text_embed(text, query, query_embed, error)) {
        return NULL;
    }

    GPtrArray *rows = db_get_all_embeddings(db, error);
    if (rows == NULL) {
        return NULL;
    }

    GPtrArray *hits = g_ptr_array_new();
    for (guint i = 0; i < rows->len; i++) {
        GtclipEmbedding *row = rows->pdata[i];
        if (row->embedding_dim != GTCLIP_EMBED_DIM) {
            g_set_error(error, GTCLIP_ERROR, 1, "El índice tiene embeddings de %d dimensiones, se esperaban %d",
                        row->embedding_dim, GTCLIP_EMBED_DIM);
            for (guint j = 0; j < hits->len; j++) {
                search_hit_free(hits->pdata[j]);
            }
            g_ptr_array_free(hits, TRUE);
            for (guint j = 0; j < rows->len; j++) {
                gtclip_embedding_free(rows->pdata[j]);
            }
            g_ptr_array_free(rows, TRUE);
            return NULL;
        }
        SearchHit *hit = g_new0(SearchHit, 1);
        hit->video_path = g_strdup(row->video_path);
        hit->timestamp_seconds = row->timestamp_seconds;
        hit->thumbnail_path = g_strdup(row->thumbnail_path);
        hit->score = cosine_similarity(query_embed, row->embedding, GTCLIP_EMBED_DIM);
        g_ptr_array_add(hits, hit);
    }
    for (guint i = 0; i < rows->len; i++) {
        gtclip_embedding_free(rows->pdata[i]);
    }
    g_ptr_array_free(rows, TRUE);

    g_ptr_array_sort(hits, cmp_score_desc);
    while (hits->len > (guint)limit) {
        SearchHit *extra = g_ptr_array_steal_index(hits, hits->len - 1);
        search_hit_free(extra);
    }
    return hits;
}
