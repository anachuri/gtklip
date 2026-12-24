#define G_LOG_DOMAIN "gtklip"
#include "search/search.h"

#include "search/cosine_similarity.h"

void search_hit_free(SearchHit *hit) {
    if (hit == NULL) {
        return;
    }
    g_free(hit->file_path);
    g_free(hit->thumbnail_path);
    g_free(hit->quote);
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

GPtrArray *search_by_embedding(const float *query_embed, GtklipDb *db, int limit, GError **error) {
    if (query_embed == NULL) {
        g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_SEARCH, "Falta el embedding de la consulta");
        return NULL;
    }
    if (limit <= 0) {
        limit = 48;
    }

    GPtrArray *rows = db_get_all_embeddings(db, error);
    if (rows == NULL) {
        return NULL;
    }

    GPtrArray *hits = g_ptr_array_new();
    for (guint i = 0; i < rows->len; i++) {
        GtklipEmbedding *row = rows->pdata[i];
        if (row->embedding_dim != GTKLIP_EMBED_DIM) {
            g_set_error(error, GTKLIP_ERROR, GTKLIP_ERR_DB,
                        "El índice tiene embeddings de %d dimensiones, se esperaban %d",
                        row->embedding_dim, GTKLIP_EMBED_DIM);
            for (guint j = 0; j < hits->len; j++) {
                search_hit_free(hits->pdata[j]);
            }
            g_ptr_array_free(hits, TRUE);
            for (guint j = 0; j < rows->len; j++) {
                gtklip_embedding_free(rows->pdata[j]);
            }
            g_ptr_array_free(rows, TRUE);
            return NULL;
        }
        SearchHit *hit = g_new0(SearchHit, 1);
        hit->file_path = g_strdup(row->file_path);
        hit->timestamp_seconds = row->timestamp_seconds;
        hit->thumbnail_path = g_strdup(row->thumbnail_path);
        hit->score = cosine_similarity(query_embed, row->embedding, GTKLIP_EMBED_DIM);
        g_ptr_array_add(hits, hit);
    }
    for (guint i = 0; i < rows->len; i++) {
        gtklip_embedding_free(rows->pdata[i]);
    }
    g_ptr_array_free(rows, TRUE);

    g_ptr_array_sort(hits, cmp_score_desc);
    while (hits->len > (guint)limit) {
        SearchHit *extra = g_ptr_array_steal_index(hits, hits->len - 1);
        search_hit_free(extra);
    }
    return hits;
}

GPtrArray *search_query(MclipText *text, GtklipDb *db, const char *query, int limit, GError **error) {
    float query_embed[GTKLIP_EMBED_DIM];
    if (!mclip_text_embed(text, query, query_embed, error)) {
        return NULL;
    }
    return search_by_embedding(query_embed, db, limit, error);
}

GPtrArray *search_transcript(GtklipDb *db, const char *query, int limit, GError **error) {
    if (limit <= 0) {
        limit = 48;
    }
    GPtrArray *said = db_search_transcripts(db, query, limit, error);
    if (said == NULL) {
        return NULL;
    }
    GPtrArray *hits = g_ptr_array_new();
    for (guint i = 0; i < said->len; i++) {
        GtklipTranscriptHit *row = said->pdata[i];
        SearchHit *hit = g_new0(SearchHit, 1);
        hit->file_path = g_strdup(row->file_path);
        hit->timestamp_seconds = row->t0_seconds;
        hit->thumbnail_path = g_strdup(row->thumbnail_path);
        hit->quote = g_strdup(row->text);
        hit->score = row->rank;
        g_ptr_array_add(hits, hit);
    }
    g_ptr_array_free(said, TRUE);
    return hits;
}

GPtrArray *search_all(MclipText *text, GtklipDb *db, const char *query, int limit, GError **error) {
    if (limit <= 0) {
        limit = 48;
    }
    int transcript_limit = limit / 2;
    if (transcript_limit < 1) {
        transcript_limit = 1;
    }
    GPtrArray *hits = search_transcript(db, query, transcript_limit, error);
    if (hits == NULL) {
        return NULL;
    }

    if (text != NULL && (int)hits->len < limit) {
        GError *visual_error = NULL;
        GPtrArray *visual = search_query(text, db, query, limit - (int)hits->len, &visual_error);
        if (visual == NULL) {
            if (hits->len == 0) {
                g_propagate_error(error, visual_error);
                g_ptr_array_free(hits, TRUE);
                return NULL;
            }
            g_clear_error(&visual_error);
        } else {
            for (guint i = 0; i < visual->len; i++) {
                g_ptr_array_add(hits, visual->pdata[i]);
                visual->pdata[i] = NULL;
            }
            g_ptr_array_free(visual, TRUE);
        }
    }
    return hits;
}
