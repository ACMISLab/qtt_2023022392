/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3368
 * Dataset record id: teacher::codenet_802bc4ff8388bab9_simple_seed::grounded_direct_v1
 * sample_id: codenet_802bc4ff8388bab9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void simple_seed_fp(long long n, long long m, long long start, const long long *edges, const double *w, double *cost) {
    double neg_inf = -1.0e300;
    for (long long i = 0; i < n; ++i) {
        cost[i] = neg_inf;
    }
    if (start >= 0 && start < n) {
        cost[start] = 0.0;
    }
    for (long long i = 0; i < m; ++i) {
        long long src = edges[2 * i];
        long long dst = edges[2 * i + 1];
        double csrc = cost[src];
        double cur = cost[dst];
        double cand = csrc + w[i];
        cost[dst] = (cand > cur) ? cand : cur;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp(long long n, long long m, long long start, const long long *edges, const double *w, double *cost)
{
    const double neg_inf = -1.0e300;

    if (n > 0) {
        double *p = cost;
        double *end = cost + n;
        while (p < end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(end - p));
        vfloat64m1_t v = __riscv_vfmv_v_f_f64m1(neg_inf, vl);
            __riscv_vse64_v_f64m1(p, v, vl);
            p += vl;
        }
    }

    if (start >= 0 && start < n) {
        cost[start] = 0.0;
    }

    for (long long e = 0; e < m; ++e) {
        long long src = edges[2 * e];
        long long dst = edges[2 * e + 1];
        double csrc = cost[src];
        double cur = cost[dst];
        double cand = csrc + w[e];
        cost[dst] = (cand > cur) ? cand : cur;
    }
}
