#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NPY_TARGET_VERSION NPY_1_22_API_VERSION
#include <numpy/arrayobject.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* NumPy owns the lifetime of each allocation. Only its free callback pools it. */
typedef union Block Block;
union Block { struct { size_t cap, requested; Block *next; } h; char align[64]; };
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Block *head = NULL;
static size_t cached = 0, live = 0, peak_live = 0;
static size_t hits = 0, misses = 0, reused_bytes = 0;
static const size_t unit = 1024 * 1024;
static const size_t limit = (size_t)12 * 1024 * 1024 * 1024;

static void *pool_malloc(void *ctx, size_t n) {
    (void)ctx;
    if (n > SIZE_MAX - unit - sizeof(Block)) return NULL;
    size_t cap = n >= unit ? ((n + unit - 1) / unit) * unit : (n ? n : 1);
    Block *b = NULL;
    pthread_mutex_lock(&lock);
    if (n >= unit) {
        Block **p = &head;
        while (*p) {
            if ((*p)->h.cap == cap) {
                b = *p; *p = b->h.next; cached -= cap;
                hits++; reused_bytes += n; break;
            }
            p = &(*p)->h.next;
        }
    }
    if (!b) misses++;
    pthread_mutex_unlock(&lock);
    if (!b && posix_memalign((void **)&b, 64, sizeof(Block) + cap)) return NULL;
    b->h.cap = cap; b->h.requested = n; b->h.next = NULL;
    pthread_mutex_lock(&lock);
    live += cap; if (live > peak_live) peak_live = live;
    pthread_mutex_unlock(&lock);
    return b + 1;
}
static void pool_free(void *ctx, void *ptr, size_t n) {
    (void)ctx; (void)n;
    if (!ptr) return;
    Block *b = ((Block *)ptr) - 1;
    pthread_mutex_lock(&lock);
    live -= b->h.cap;
    /* Retire cold sizes when the rollout changes, rather than letting R1
       allocations permanently prevent caching the larger R12 buffers. */
    while (b->h.cap >= unit && b->h.cap <= limit && b->h.cap > limit - cached) {
        Block **p = &head;
        while ((*p)->h.next) p = &(*p)->h.next;
        Block *victim = *p; *p = NULL;
        cached -= victim->h.cap;
        free(victim);
    }
    if (b->h.cap >= unit && b->h.cap <= limit - cached) {
        b->h.next = head; head = b; cached += b->h.cap; b = NULL;
    }
    pthread_mutex_unlock(&lock);
    free(b);
}
static void *pool_calloc(void *ctx, size_t count, size_t size) {
    if (size && count > SIZE_MAX / size) return NULL;
    size_t n = count * size;
    void *ptr = pool_malloc(ctx, n);
    if (ptr) memset(ptr, 0, n);
    return ptr;
}
static void *pool_realloc(void *ctx, void *ptr, size_t n) {
    if (!ptr) return pool_malloc(ctx, n);
    if (!n) { pool_free(ctx, ptr, 0); return NULL; }
    Block *b = ((Block *)ptr) - 1;
    if (n <= b->h.cap) { b->h.requested = n; return ptr; }
    void *out = pool_malloc(ctx, n);
    if (!out) return NULL;
    memcpy(out, ptr, b->h.requested);
    pool_free(ctx, ptr, 0);
    return out;
}
static PyDataMem_Handler handler = {
    "np16_bounded_reuse", 1,
    {NULL, pool_malloc, pool_calloc, pool_realloc, pool_free}
};
static PyObject *enable(PyObject *self, PyObject *args) {
    PyObject *capsule = PyCapsule_New(&handler, "mem_handler", NULL);
    if (!capsule) return NULL;
    PyObject *old = PyDataMem_SetHandler(capsule);
    Py_DECREF(capsule); return old;
}
static PyObject *restore(PyObject *self, PyObject *old) {
    return PyDataMem_SetHandler(old);
}
static PyObject *stats(PyObject *self, PyObject *args) {
    pthread_mutex_lock(&lock);
    size_t a=cached,b=live,c=peak_live,d=hits,e=misses,f=reused_bytes;
    pthread_mutex_unlock(&lock);
    return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:K}",
        "cached_bytes",(unsigned long long)a,"live_bytes",(unsigned long long)b,
        "peak_live_bytes",(unsigned long long)c,"hits",(unsigned long long)d,
        "misses",(unsigned long long)e,"reused_bytes",(unsigned long long)f);
}
static PyObject *clear(PyObject *self, PyObject *args) {
    pthread_mutex_lock(&lock);
    Block *b=head; head=NULL; cached=0;
    pthread_mutex_unlock(&lock);
    while(b) { Block *next=b->h.next; free(b); b=next; }
    Py_RETURN_NONE;
}
static PyMethodDef methods[] = {
    {"enable",enable,METH_NOARGS,NULL}, {"restore",restore,METH_O,NULL},
    {"stats",stats,METH_NOARGS,NULL}, {"clear",clear,METH_NOARGS,NULL}, {NULL,NULL,0,NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,"np16_pool",NULL,-1,methods};
PyMODINIT_FUNC PyInit_np16_pool(void) { import_array(); return PyModule_Create(&module); }
