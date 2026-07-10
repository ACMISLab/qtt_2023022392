/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2193
 * Dataset record id: teacher::codenet_4fcf3d209c5bb19e_variant_a::grounded_direct_v1
 * sample_id: codenet_4fcf3d209c5bb19e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long scalar_stride_window_gain(const int *v, int n, int t, int stride, long long *prefix, long long *scores) {
    const long long neg_inf = -2305843009213693952LL;
    if (!v || !prefix || !scores || n <= 0 || t <= 0 || stride <= 0) {
        return 0;
    }

    if (t > n) {
        t = n;
    }

    prefix[0] = 0;
    for (int i = 0; i < n; ++i) {
        prefix[i + 1] = prefix[i] + (long long)*(v + i);
    }

    long long best_window = neg_inf;
    long long best_score = neg_inf;

    for (int i = n; i >= 0; --i) {
        if (i + t <= n) {
            long long window_sum = prefix[i + t] - prefix[i];
            if (window_sum > best_window) {
                best_window = window_sum;
            }
        }

        long long cur = neg_inf;
        if (best_window != neg_inf && (i % stride) == 0) {
            cur = best_window - prefix[i];
            if (i < n) {
                long long x = (long long)*(v + i);
                if (x < 0) {
                    cur += x;
                } else if (x > 9) {
                    cur -= x / 3;
                }
            }
            if (cur > best_score) {
                best_score = cur;
            }
        }
        scores[i] = cur;
    }

    long long reduction = 0;
    for (int i = 0; i < n; i += stride) {
        long long x = (long long)*(v + i);
        if (x >= 0) {
            reduction += x;
        } else {
            reduction -= x / 2;
        }
    }

    if (best_score == neg_inf) {
        return reduction;
    }
    return best_score + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long scalar_stride_window_gain(const int *v, int n, int t, int stride, long long *prefix, long long *scores)
{
    const long long neg_inf = -2305843009213693952LL;
    if (!v || !prefix || !scores || n <= 0 || t <= 0 || stride <= 0) {
        return 0;
    }

    if (t > n) {
        t = n;
    }

    int64_t vals[n];
    for (int i = 0; i < n; ++i) {
        vals[i] = (int64_t)v[i];
    }

    prefix[0] = 0;
    for (int i = 0; i < n; ++i) {
        prefix[i + 1] = prefix[i] + vals[i];
    }

    long long best_window = neg_inf;
    long long best_score = neg_inf;

    for (int i = n; i >= 0; --i) {
        if (i + t <= n) {
            long long window_sum = prefix[i + t] - prefix[i];
            if (window_sum > best_window) {
                best_window = window_sum;
            }
        }

        long long cur = neg_inf;
        if (best_window != neg_inf && (i % stride) == 0) {
            cur = best_window - prefix[i];
            if (i < n) {
                long long x = vals[i];
                if (x < 0) {
                    cur += x;
                } else if (x > 9) {
                    cur -= x / 3;
                }
            }
            if (cur > best_score) {
                best_score = cur;
            }
        }
        scores[i] = cur;
    }

    int m = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int64_t);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)m);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int k = 0; k < m; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - k));
        const int64_t *base = vals + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint64m1_t vx = __riscv_vlse64_v_i64m1(base, byte_stride, vl);
        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vx, 0, vl);
        vint64m1_t vdiv2 = __riscv_vdiv_vx_i64m1(vx, 2, vl);
        vint64m1_t vnegdiv2 = __riscv_vneg_v_i64m1(vdiv2, vl);
        vint64m1_t vterm = __riscv_vmerge_vvm_i64m1(vx, vnegdiv2, mneg, vl);

        vacc = __riscv_vadd_vv_i64m1(vacc, vterm, vl);
        k += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlred);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlred);
    long long reduction = 0;
    __riscv_vse64_v_i64m1((int64_t *)&reduction, vred, 1);

    if (best_score == neg_inf) {
        return reduction;
    }
    return best_score + reduction;
}
