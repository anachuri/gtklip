#define G_LOG_DOMAIN "gtklip"
#include "common.h"

#include <math.h>

GQuark gtklip_error_quark(void) {
    return g_quark_from_static_string("gtklip-error");
}

const char *gtklip_error_user_message(const GError *error, const char *fallback) {
    const char *safe_fallback = fallback != NULL ? fallback : "Ocurrió un error inesperado.";
    if (error == NULL) {
        return safe_fallback;
    }
    if (error->domain != GTKLIP_ERROR) {
        return safe_fallback;
    }
    switch ((GtklipErrorCode)error->code) {
    case GTKLIP_ERR_CANCELLED:
    case GTKLIP_ERR_USER:
        return error->message != NULL && error->message[0] != '\0' ? error->message : safe_fallback;
    case GTKLIP_ERR_MODELS_MISSING:
        return "Faltan los archivos necesarios para analizar imágenes y texto. Reinstalá la aplicación o verificá la instalación.";
    case GTKLIP_ERR_VOICE_MISSING:
        return "Faltan los archivos necesarios para transcribir audio. Reinstalá la aplicación o verificá la instalación.";
    case GTKLIP_ERR_MODEL_RUNTIME:
        return "No se pudo completar el análisis en este equipo. Probá reiniciar la aplicación.";
    case GTKLIP_ERR_DB:
        return "No se pudo acceder al índice guardado.";
    case GTKLIP_ERR_VIDEO_READ:
        return "No se pudo procesar el video. Verificá que el archivo no esté dañado.";
    case GTKLIP_ERR_AUDIO_TRANSCRIBE:
        return "No se pudo transcribir el audio de este archivo.";
    case GTKLIP_ERR_IMAGE_READ:
        return "No se pudo usar esa imagen. Probá con otro archivo JPG o PNG.";
    case GTKLIP_ERR_PREVIEW:
        return "No se pudo generar la vista previa del video.";
    case GTKLIP_ERR_CUT:
        return "No se pudo guardar el recorte del video.";
    case GTKLIP_ERR_STORAGE:
        return "No se pudieron guardar los archivos temporales. Verificá el espacio disponible y los permisos.";
    case GTKLIP_ERR_SEARCH:
        return "No se pudo completar la búsqueda.";
    case GTKLIP_ERR_GENERIC:
    default:
        return safe_fallback;
    }
}

const char *gtklip_ui_error(const char *context, const GError *error, const char *fallback) {
    if (error != NULL) {
        gboolean user_facing = error->domain == GTKLIP_ERROR &&
                               (error->code == GTKLIP_ERR_CANCELLED || error->code == GTKLIP_ERR_USER);
        if (!user_facing) {
            g_warning("[%s] %s", context != NULL ? context : "gtklip",
                      error->message != NULL ? error->message : "error sin detalle");
        }
    }
    return gtklip_error_user_message(error, fallback);
}

void gtklip_l2_normalize(float *v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += (double)v[i] * (double)v[i];
    }
    if (sum <= 0.0) {
        return;
    }
    float inv = (float)(1.0 / sqrt(sum));
    for (int i = 0; i < n; i++) {
        v[i] *= inv;
    }
}
