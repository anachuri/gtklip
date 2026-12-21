#pragma once

#include "indexer/db.h"

/* Drops every indexed path that is no longer a regular file, including its cache.
 * A path that is still on disk is left as it is. Returns TRUE when there was nothing to drop. */
gboolean index_drop_missing(GtklipDb *db, const char *cache_dir, GError **error);
