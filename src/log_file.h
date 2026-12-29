#pragma once

/* Mirrors gtklip log messages to <cache dir>/logs/gtklip.log in addition to
 * stderr/journal. Safe to call once at startup; failures are ignored. */
void gtklip_log_file_install(void);
