#include "CAccelerateShim.h"

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void oas_gemm(int transA, int transB, int m, int n, int k,
              const double *a, int lda, const double *b, int ldb, double *c) {
    cblas_dgemm(CblasColMajor, transA ? CblasTrans : CblasNoTrans,
                transB ? CblasTrans : CblasNoTrans,
                m, n, k, 1.0, a, lda, b, ldb, 0.0, c, m);
}

int oas_potrf_lower(int n, double *a) {
    int info = 0;
    dpotrf_("L", &n, a, &n, &info);
    return info;
}

void oas_trsm(int lower, int trans, int n, int nrhs, const double *t, double *b) {
    cblas_dtrsm(CblasColMajor, CblasLeft, lower ? CblasLower : CblasUpper,
                trans ? CblasTrans : CblasNoTrans, CblasNonUnit,
                n, nrhs, 1.0, t, n, b, n);
}

int oas_geqp3(int m, int n, double *a, int *pivots, double *tau) {
    int info = 0, lwork = -1;
    double query = 0;
    for (int j = 0; j < n; j++) pivots[j] = 0;
    dgeqp3_(&m, &n, a, &m, pivots, tau, &query, &lwork, &info);
    if (info != 0) return info;
    lwork = (int)query;
    double *work = malloc(sizeof(double) * (size_t)lwork);
    if (!work) return -999;
    dgeqp3_(&m, &n, a, &m, pivots, tau, work, &lwork, &info);
    free(work);
    return info;
}

int oas_ormqr_transposed(int m, int nrhs, int k, double *a, const double *tau, double *c) {
    int info = 0, lwork = -1;
    double query = 0;
    dormqr_("L", "T", &m, &nrhs, &k, a, &m, tau, c, &m, &query, &lwork, &info);
    if (info != 0) return info;
    lwork = (int)query;
    double *work = malloc(sizeof(double) * (size_t)lwork);
    if (!work) return -999;
    dormqr_("L", "T", &m, &nrhs, &k, a, &m, tau, c, &m, work, &lwork, &info);
    free(work);
    return info;
}

int oas_syevd(int n, double *a, double *w) {
    int info = 0, lwork = -1, liwork = -1, iquery = 0;
    double query = 0;
    dsyevd_("V", "L", &n, a, &n, w, &query, &lwork, &iquery, &liwork, &info);
    if (info != 0) return info;
    lwork = (int)query;
    liwork = iquery;
    double *work = malloc(sizeof(double) * (size_t)lwork);
    int *iwork = malloc(sizeof(int) * (size_t)liwork);
    if (!work || !iwork) { free(work); free(iwork); return -999; }
    dsyevd_("V", "L", &n, a, &n, w, work, &lwork, iwork, &liwork, &info);
    free(work);
    free(iwork);
    return info;
}
#endif
