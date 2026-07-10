/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5083
 * Dataset record id: teacher::codenet_c78387daa497976d_variant_a::grounded_direct_v1
 * sample_id: codenet_c78387daa497976d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int smooth_stride_signal(int *values, int n, int stride, int rounds, int limit) {
    if (values == 0 || n <= 0 || rounds <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int total_adjust = 0;

    for (int r = 0; r < rounds; ++r) {
        int changed = 0;

        for (int i = stride; i + stride < n; i += stride) {
            int *left = values + (i - stride);
            int *mid = values + i;
            int *right = values + (i + stride);

            if (*mid > *left && *mid > *right) {
                int neighbor_max = (*left > *right) ? *left : *right;
                int delta = *mid - neighbor_max;
                if (delta > limit) {
                    delta = limit;
                }
                if (delta > 0) {
                    *mid -= delta;
                    total_adjust += delta;
                    changed = 1;
                }
            } else if (*mid < *left && *mid < *right) {
                int neighbor_min = (*left < *right) ? *left : *right;
                int delta = neighbor_min - *mid;
                if (delta > limit) {
                    delta = limit;
                }
                if (delta > 0) {
                    *mid += delta;
                    total_adjust += delta;
                    changed = 1;
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    int reduced_sum = 0;
    for (int i = 0; i < n; i += stride) {
        reduced_sum += values[i];
    }

    return reduced_sum - total_adjust;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_stride_signal(int *values, int n, int stride, int rounds, int limit)
{
    if (values == 0 || n <= 0 || rounds <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int sampled_count = (n + stride - 1) / stride;
    int interior_count = sampled_count - 2;
    if (interior_count < 0) {
        interior_count = 0;
    }

    int total_adjust = 0;

    for (int r = 0; r < rounds; ++r) {
        int changed = 0;

        int *mid = values + stride;
        int *right = mid + stride;

        for (int i = 0; i < interior_count; ++i) {
            int *left = mid - stride;

            int m = *mid;
            int l = *left;
            int rr = *right;

            if (m > l && m > rr) {
                int neighbor_max = (l > rr) ? l : rr;
                int delta = m - neighbor_max;
                if (delta > limit) {
                    delta = limit;
                }
                if (delta > 0) {
                    m -= delta;
                    *mid = m;
                    total_adjust += delta;
                    changed = 1;
                }
            } else if (m < l && m < rr) {
                int neighbor_min = (l < rr) ? l : rr;
                int delta = neighbor_min - m;
                if (delta > limit) {
                    delta = limit;
                }
                if (delta > 0) {
                    m += delta;
                    *mid = m;
                    total_adjust += delta;
                    changed = 1;
                }
            }

            mid = right;
            right += stride;
        }

        if (!changed) {
            break;
        }
    }

    int reduced_sum = 0;
    if (sampled_count > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)sampled_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int base = 0;
        while (base < sampled_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sampled_count - base));
            vint32m1_t v = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)base * (ptrdiff_t)stride, byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            base += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        reduced_sum = __riscv_vmv_x_s_i32m1_i32(vres);
    }

    return reduced_sum - total_adjust;
}
