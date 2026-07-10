/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2152
 * Dataset record id: teacher::codenet_4e1334baf839f6ce_variant_a::grounded_direct_v1
 * sample_id: codenet_4e1334baf839f6ce_variant_a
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
long long refine_stride_order_score(int *a, int n, int stride, int passes, int clip)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }
    if (clip < 0) {
        clip = -clip;
    }

    for (int p = 0; p < passes; ++p) {
        int moved = 0;
        int start = p % stride;
        for (int i = start; i + stride < n; i += stride) {
            int *left = a + i;
            int *right = left + stride;

            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
                moved = 1;
            } else {
                int diff = *left - *right;
                if (diff > clip) {
                    *left -= diff / 4;
                    *right += diff / 8;
                }
            }
        }
        if (!moved && p > 0) {
            break;
        }
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        int v = a[i];
        if ((i % stride) == 0) {
            score += (long long)v * (i + 1);
        } else if (v >= 0) {
            score += v;
        } else {
            score -= v;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long refine_stride_order_score(int *a, int n, int stride, int passes, int clip)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }
    if (clip < 0) {
        clip = -clip;
    }

    for (int p = 0; p < passes; ++p) {
        int moved = 0;
        int start = p % stride;
        for (int i = start; i + stride < n; i += stride) {
            int *left = a + i;
            int *right = left + stride;

            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
                moved = 1;
            } else {
                int diff = *left - *right;
                if (diff > clip) {
                    *left -= diff / 4;
                    *right += diff / 8;
                }
            }
        }
        if (!moved && p > 0) {
            break;
        }
    }

    long long score = 0;

    for (int i = 0; i < n; ++i) {
        if ((i % stride) != 0) {
            int v = a[i];
            if (v >= 0) {
                score += (long long)v;
            } else {
                score -= (long long)v;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    long long *weighted_terms = (long long *)__builtin_alloca((size_t)count * sizeof(long long));
    for (int k = 0; k < count; ++k) {
        int idx = k * stride;
        weighted_terms[k] = (long long)a[idx] * (long long)(idx + 1);
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    size_t i = 0;
    size_t count_sz = (size_t)count;
    for (; i + vlmax <= count_sz; i += vlmax) {
        vint64m1_t vterms =
            __riscv_vle64_v_i64m1((const int64_t *)(weighted_terms + i), vlmax);
        vsum = __riscv_vadd_vv_i64m1(vsum, vterms, vlmax);
    }
    if (i < count_sz) {
        size_t vl = count_sz - i;
        vint64m1_t vterms =
            __riscv_vle64_v_i64m1((const int64_t *)(weighted_terms + i), vl);
        vsum = __riscv_vadd_vv_i64m1_tu(vsum, vsum, vterms, vl);
        (void)__riscv_vsetvl_e64m1(vlmax);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
    long long weighted_sum = 0;
    __riscv_vse64_v_i64m1((int64_t *)&weighted_sum, vred, 1);
    score += weighted_sum;

    return score;
}
