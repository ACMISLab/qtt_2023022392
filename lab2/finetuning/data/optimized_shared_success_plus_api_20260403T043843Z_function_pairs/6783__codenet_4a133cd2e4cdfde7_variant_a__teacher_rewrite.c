/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6783
 * Dataset record id: teacher::codenet_4a133cd2e4cdfde7_variant_a::grounded_direct_v1
 * sample_id: codenet_4a133cd2e4cdfde7_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int refine_search_and_accumulate(const int *A, int n, int target, int absolutePrecision, int stride, long long *window_sum) {
    if (A == 0 || n <= 0) {
        if (window_sum) {
            *window_sum = 0;
        }
        return -1;
    }

    if (absolutePrecision < 1) {
        absolutePrecision = 1;
    }
    if (stride < 1) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int best_index = -1;
    int best_diff = 2147483647;

    while (left <= right) {
        int span = right - left + 1;
        if (span <= absolutePrecision) {
            long long sum = 0;
            for (int offset = 0; offset < stride; ++offset) {
                for (int i = left + offset; i <= right; i += stride) {
                    int v = A[i];
                    int diff = v - target;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    sum += (long long)v;
                    if (best_index < 0 || diff < best_diff || (diff == best_diff && i < best_index)) {
                        best_diff = diff;
                        best_index = i;
                    }
                }
            }
            if (window_sum) {
                *window_sum = sum;
            }
            return best_index;
        }

        int m1 = left + (right - left) / 3;
        int m2 = right - (right - left) / 3;

        int d1 = A[m1] - target;
        if (d1 < 0) {
            d1 = -d1;
        }
        if (best_index < 0 || d1 < best_diff || (d1 == best_diff && m1 < best_index)) {
            best_diff = d1;
            best_index = m1;
        }

        int d2 = A[m2] - target;
        if (d2 < 0) {
            d2 = -d2;
        }
        if (d2 < best_diff || (d2 == best_diff && m2 < best_index)) {
            best_diff = d2;
            best_index = m2;
        }

        if (target < A[m1]) {
            right = m1 - 1;
        } else if (target > A[m2]) {
            left = m2 + 1;
        } else {
            left = m1 + 1;
            right = m2 - 1;
        }
    }

    if (window_sum) {
        *window_sum = 0;
    }
    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_search_and_accumulate(const int *A, int n, int target, int absolutePrecision, int stride, long long *window_sum)
{
    if (A == 0 || n <= 0) {
        if (window_sum) {
            *window_sum = 0;
        }
        return -1;
    }

    if (absolutePrecision < 1) {
        absolutePrecision = 1;
    }
    if (stride < 1) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int best_index = -1;
    int best_diff = 2147483647;

    while (left <= right) {
        int span = right - left + 1;
        if (span <= absolutePrecision) {
            for (int offset = 0; offset < stride; ++offset) {
                for (int i = left + offset; i <= right; i += stride) {
                    int v = A[i];
                    int diff = v - target;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    if (best_index < 0 || diff < best_diff || (diff == best_diff && i < best_index)) {
                        best_diff = diff;
                        best_index = i;
                    }
                }
            }

            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int offset = 0; offset < stride; ++offset) {
                int i = left + offset;
                if (i > right) {
                    continue;
                }
                while (i <= right) {
                    int remaining = (right - i) / stride + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(A + i), byte_stride, vl);
                    vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);
                    i += (int)vl * stride;
                }
            }

            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
            long sum;
            __riscv_vse64_v_i64m1(&sum, red, 1);

            if (window_sum) {
                *window_sum = (long long)sum;
            }
            return best_index;
        }

        int m1 = left + (right - left) / 3;
        int m2 = right - (right - left) / 3;

        int d1 = A[m1] - target;
        if (d1 < 0) {
            d1 = -d1;
        }
        if (best_index < 0 || d1 < best_diff || (d1 == best_diff && m1 < best_index)) {
            best_diff = d1;
            best_index = m1;
        }

        int d2 = A[m2] - target;
        if (d2 < 0) {
            d2 = -d2;
        }
        if (d2 < best_diff || (d2 == best_diff && m2 < best_index)) {
            best_diff = d2;
            best_index = m2;
        }

        if (target < A[m1]) {
            right = m1 - 1;
        } else if (target > A[m2]) {
            left = m2 + 1;
        } else {
            left = m1 + 1;
            right = m2 - 1;
        }
    }

    if (window_sum) {
        *window_sum = 0;
    }
    return best_index;
}
