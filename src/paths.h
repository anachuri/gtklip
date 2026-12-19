#pragma once

/* Directory that contains clip-vision.onnx, clip-text.onnx, vocab.json and merges.txt.
 * Returns NULL if the vision model is not on disk yet. */
char *gtclip_models_dir(void);

char *gtclip_db_path(void);
char *gtclip_cache_dir(void);
