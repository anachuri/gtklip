#pragma once

/* Directory that contains clip-vision.onnx, clip-text.onnx, vocab.json and merges.txt.
 * Returns NULL if the vision model is not on disk yet. */
char *gtklip_models_dir(void);

char *gtklip_db_path(void);
char *gtklip_cache_dir(void);
