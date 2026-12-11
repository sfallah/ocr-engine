/* What _imaging.c and decode.c do around libImaging on the PNG path: core.new(), putpalette(), the zip decoder's
   set-up and setimage(), convert() */
#include "pil.h"

#include "Imaging.h"
#include "ZipCodecs.h"

struct pil_png {
    Imaging im;
    struct ImagingCodecStateInstance state;
};

/* _imaging.c's error functions; the callers here return their own messages */
void * ImagingError_MemoryError(void) { return NULL; }
void * ImagingError_ModeError(void) { return NULL; }
void * ImagingError_Mismatch(void) { return NULL; }
void * ImagingError_ValueError(const char * message) { (void) message; return NULL; }
void ImagingSectionEnter(ImagingSectionCookie * cookie) { (void) cookie; }
void ImagingSectionLeave(ImagingSectionCookie * cookie) { (void) cookie; }

pil_png * pil_new(const char * mode, int w, int h) {
    pil_png * p = calloc(1, sizeof(pil_png));
    if (!p) return NULL;
    p->im = ImagingNew(findModeID(mode), w, h);
    if (!p->im) {
        free(p);
        return NULL;
    }
    return p;
}

void pil_free(pil_png * p) {
    if (!p) return;
    if (p->state.context) ImagingZipDecodeCleanup(&p->state);
    free(p->state.buffer);
    free(p->state.context);
    ImagingDelete(p->im);
    free(p);
}

int pil_is(const pil_png * p, const char * mode) {
    return p->im->mode == findModeID(mode);
}

const char * pil_putpalette(pil_png * p, const unsigned char * data, size_t n) {
    Imaging im = p->im;
    if (im->mode != IMAGING_MODE_L && im->mode != IMAGING_MODE_LA && im->mode != IMAGING_MODE_P && im->mode != IMAGING_MODE_PA) {
        return "image has wrong mode";
    }
    int bits;
    ImagingShuffler unpack = ImagingFindUnpacker(IMAGING_MODE_RGB, findRawModeID("RGB"), &bits);
    if ((Py_ssize_t) n * 8 / bits > 256) return "invalid palette size";
    ImagingPaletteDelete(im->palette);
    if (im->mode == IMAGING_MODE_LA) im->mode = IMAGING_MODE_PA;
    else if (im->mode == IMAGING_MODE_L) im->mode = IMAGING_MODE_P;
    im->palette = ImagingPaletteNew(IMAGING_MODE_RGB);
    im->palette->size = (int) ((Py_ssize_t) n * 8 / bits);
    unpack(im->palette->palette, data, im->palette->size);
    return NULL;
}

const char * pil_setimage(pil_png * p, const char * rawmode, int x0, int y0, int x1, int y1, int interlaced) {
    Imaging im = p->im;
    ImagingCodecState state = &p->state;
    /* PyImaging_ZipDecoderNew() */
    state->context = calloc(1, sizeof(ZIPSTATE));
    if (!state->context) return "out of memory";
    int bits;
    state->shuffle = ImagingFindUnpacker(im->mode, findRawModeID(rawmode), &bits);
    if (!state->shuffle) return "unknown raw mode for given image mode";
    state->bits = bits;
    ((ZIPSTATE *) state->context)->interlaced = interlaced;
    /* _setimage() */
    if (x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 > im->xsize || y1 > im->ysize) {
        return "tile cannot extend outside image";
    }
    state->xoff = x0;
    state->yoff = y0;
    state->xsize = x1 - x0;
    state->ysize = y1 - y0;
    if (state->xsize > INT_MAX / state->bits - 7) return "out of memory (row too long)";
    state->bytes = (state->bits * state->xsize + 7) / 8;
    state->buffer = calloc(1, state->bytes);
    if (!state->buffer) return "out of memory";
    return NULL;
}

int pil_decode(pil_png * p, const unsigned char * buf, int len) {
    return ImagingZipDecode(p->im, &p->state, (UINT8 *) buf, len);
}

int pil_errcode(const pil_png * p) {
    return p->state.errcode;
}

int pil_unused_index(const pil_png * p) {
    char used[256] = {0};
    for (int y = 0; y < p->im->ysize; y++) {
        for (int x = 0; x < p->im->xsize; x++) used[p->im->image8[y][x]] = 1;
    }
    for (int i = 0; i < 256; i++) {
        if (!used[i]) return 1;
    }
    return 0;
}

int pil_to_rgb(const pil_png * p, unsigned char * out) {
    /* Image.convert() passes Dither.FLOYDSTEINBERG; no conversion to RGB uses it */
    Imaging rgb = ImagingConvert(p->im, IMAGING_MODE_RGB, NULL, 3);
    if (!rgb) return 0;
    for (int y = 0; y < rgb->ysize; y++) {
        for (int x = 0; x < rgb->xsize; x++, out += 3) memcpy(out, &rgb->image[y][4 * x], 3);
    }
    ImagingDelete(rgb);
    return 1;
}
