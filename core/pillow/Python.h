/* Stands in for Python.h when libImaging is built without Python: the C headers it brings, Py_ssize_t, and the
   Python calls Storage.c makes on its Arrow paths, which the engine never takes. */
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#define HAVE_PROTOTYPES 1
#define STDC_HEADERS 1

typedef ssize_t Py_ssize_t;
typedef struct _object PyObject;

#define Py_INCREF(o) ((void) (o))
#define Py_DECREF(o) ((void) (o))
#define PyErr_Clear() ((void) 0)
#define PyCapsule_GetPointer(o, name) ((void) (o), (void *) 0)
