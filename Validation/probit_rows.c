/* The multinomial probit for one row after another (Docs/Maths.md, section 12). Compiled and read by helpers.R.
   The integral (137) is a sum over one fixed grid, or one around the peak where an a_m is far below zero, and the derivatives in the a_m are those of the product under it, before the division. */
#include <math.h>
#include <Rmath.h>
#define MOST 8

static double density(double z) { return 0.3989422804014327 * exp(-0.5 * z * z); }

void probit_rows(double *eta, int *outcome, int *cells, int *categories, int *second, double *logs, double *g, double *H) {
  int n = *cells, E = *categories;
  double h = M_PI * sqrt(2.0 / (26 * (E + 1)));
  int steps = (int) floor(20.5 / h) + 1;
  for (int i = 0; i < n; i++) {
    int y = outcome[i], other[MOST];
    double a[MOST], first[MOST] = {0}, bend[MOST][MOST] = {{0}}, turn[MOST][MOST], total = 0;
    double own = y ? eta[i + (y - 1) * n] : 0;
    for (int m = 0; m < E; m++) {
      other[m] = m + (m >= y);
      a[m] = M_SQRT2 * (own - (other[m] ? eta[i + (other[m] - 1) * n] : 0));
      for (int c = 0; c < E; c++) turn[m][c] = M_SQRT2 * ((y == c + 1) - (other[m] == c + 1));
    }
    double lowest = 0, peak = 0, top[MOST], start = -7.5, height = 0;
    for (int m = 0; m < E; m++) lowest = fmin(lowest, a[m]);
    int isFar = lowest < -12;
    if (isFar) {
      double low = 0, high = -lowest + 2;
      for (int k = 0; k < 60; k++) {
        double slope = -(peak = (low + high) / 2);
        for (int m = 0; m < E; m++) slope += exp(dnorm(peak + a[m], 0, 1, 1) - pnorm(peak + a[m], 0, 1, 1, 1));
        if (slope > 0) low = peak; else high = peak;
      }
      height = dnorm(peak, 0, 1, 1);
      for (int m = 0; m < E; m++) height += top[m] = pnorm(peak + a[m], 0, 1, 1, 1);
      start = peak - 20.5 / 2;
    }
    for (int q = 0; q < steps; q++) {
      double t = start + q * h, w = h * (isFar ? exp(0.5 * (peak - t) * (peak + t)) : density(t)), F[MOST], f[MOST];
      for (int m = 0; m < E; m++) {
        double z = t + a[m];
        F[m] = isFar ? exp(pnorm(z, 0, 1, 1, 1) - top[m]) : 0.5 * erfc(-z * M_SQRT1_2);
        f[m] = isFar ? exp(dnorm(z, 0, 1, 1) - top[m]) : density(z);
      }
      double all = w;
      for (int m = 0; m < E; m++) all *= F[m];
      total += all;
      for (int m = 0; m < E; m++) {
        double part = w * f[m];
        for (int k = 0; k < E; k++) if (k != m) part *= F[k];
        first[m] += part;
        if (!*second) continue;
        bend[m][m] -= part * (t + a[m]);
        for (int k = 0; k < m; k++) {
          double both = w * f[m] * f[k];
          for (int l = 0; l < E; l++) if (l != m && l != k) both *= F[l];
          bend[m][k] += both;
          bend[k][m] += both;
        }
      }
    }
    logs[i] = log(total) + height;
    for (int c = 0; c < E; c++) {
      g[i + c * n] = 0;
      for (int m = 0; m < E; m++) g[i + c * n] += turn[m][c] * first[m] / total;
      if (*second) for (int d = 0; d < E; d++) {
        double sum = 0;
        for (int m = 0; m < E; m++) for (int k = 0; k < E; k++)
          sum += turn[m][c] * turn[k][d] * (bend[m][k] / total - first[m] / total * first[k] / total);
        H[i + (c + d * E) * n] = sum;
      }
    }
  }
}
