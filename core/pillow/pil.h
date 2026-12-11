/* One image of Pillow's C core (third_party/pillow-12.3.0), driven as the Python layer drives it */
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pil_png pil_png;

/* Image.core.new(): all zero, a P image with a black palette; NULL if out of memory */
pil_png * pil_new(const char * mode, int w, int h);
void pil_free(pil_png * p);
int pil_is(const pil_png * p, const char * mode);
/* im.putpalette("RGB", "RGB", data); L and LA become P and PA. NULL, or the error where it raises */
const char * pil_putpalette(pil_png * p, const unsigned char * data, size_t n);
/* the zip decoder for rawmode and decoder.setimage(). NULL, or the error where they raise */
const char * pil_setimage(pil_png * p, const char * rawmode, int x0, int y0, int x1, int y1, int interlaced);
/* ImagingZipDecode(): the bytes consumed, or -1 once done; pil_errcode() is then 0 or the codec's error */
int pil_decode(pil_png * p, const unsigned char * buf, int len);
int pil_errcode(const pil_png * p);
/* a palette index no pixel uses (histogram()) */
int pil_unused_index(const pil_png * p);
/* convert("RGB") into w * h * 3 bytes; 0 if it raises */
int pil_to_rgb(const pil_png * p, unsigned char * out);

#ifdef __cplusplus
}
#endif
