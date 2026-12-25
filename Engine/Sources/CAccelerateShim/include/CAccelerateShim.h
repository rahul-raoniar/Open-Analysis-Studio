#ifndef OAS_ACCELERATE_SHIM_H
#define OAS_ACCELERATE_SHIM_H

// All matrices are dense and column-major. Functions returning int return the
// LAPACK `info` code (0 = success).

#ifdef __APPLE__
void oas_gemm(int transA, int transB, int m, int n, int k,
              const double *a, int lda, const double *b, int ldb, double *c);
int oas_potrf_lower(int n, double *a);
void oas_trsm(int lower, int trans, int n, int nrhs, const double *t, double *b);
int oas_geqp3(int m, int n, double *a, int *pivots, double *tau);
int oas_ormqr_transposed(int m, int nrhs, int k, double *a, const double *tau, double *c);
int oas_syevd(int n, double *a, double *w);
#endif

#endif
