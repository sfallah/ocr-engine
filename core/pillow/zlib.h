/* ZipDecode.c is written against the zlib API; Pillow's wheel builds zlib-ng in compatibility mode. Ours keeps the
   zng_ names, so that zlib 1.3.2 links next to it, and this maps the few names ZipDecode.c uses. */
#pragma once
#include <zlib-ng.h>

#define z_stream zng_stream
#define voidpf void *
#define inflateInit zng_inflateInit
#define inflate zng_inflate
#define inflateEnd zng_inflateEnd
