#pragma once

/* Directory that contains clip-vision.onnx, mclip-text.onnx, mclip-vocab.txt and mclip-dense.bin.
 * Returns NULL if the vision model is not on disk yet. */
char *gtklip_models_dir(void);
/* User-writable directory where first-run models are downloaded. */
char *gtklip_models_user_dir(void);

char *gtklip_db_path(void);
char *gtklip_cache_dir(void);

/* Cache entries for one source file. The leaf is the hash of the absolute path plus the basename. */
char *gtklip_frame_cache_dir(const char *cache_dir, const char *file_path);
char *gtklip_transcript_cache_dir(const char *cache_dir, const char *file_path);
char *gtklip_pcm_cache_path(const char *cache_dir, const char *file_path);
char *gtklip_preview_cache_dir(const char *cache_dir, const char *file_path);
/* Removes that file's frame JPEGs, transcript JPEGs, preview clips and PCM. Missing entries are left alone. */
void gtklip_cache_forget_file(const char *cache_dir, const char *file_path);
