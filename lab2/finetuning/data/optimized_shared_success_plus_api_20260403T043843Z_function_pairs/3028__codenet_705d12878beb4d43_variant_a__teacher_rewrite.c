/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3028
 * Dataset record id: teacher::codenet_705d12878beb4d43_variant_a::grounded_direct_v1
 * sample_id: codenet_705d12878beb4d43_variant_a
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
int count_strided_quad_sums(const int *arr, int n, int stride, int target, int *residual_bins, int bin_count) {
    int matches = 0;

    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    if (residual_bins == 0 || bin_count <= 0) {
        for (int i = 0; i + 3 * stride < n; i += stride) {
            int sum = arr[i] + arr[i + stride] + arr[i + 2 * stride] + arr[i + 3 * stride];
            if (sum == target) {
                matches++;
            }
        }
        return matches;
    }

    for (int lane = 0; lane < stride; ++lane) {
        int local_idx = 0;
        for (int i = lane; i + 3 * stride < n; i += stride) {
            const int *p = arr + i;
            int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
            int diff = sum - target;
            int bin = (lane + local_idx) % bin_count;

            if (diff == 0) {
                matches++;
                residual_bins[bin] += 1;
            } else if (diff > 0) {
                residual_bins[bin] -= diff;
            } else {
                residual_bins[bin] += -diff;
            }

            local_idx++;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_sums(const int *arr, int n, int stride, int target, int *residual_bins, int bin_count)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    if (residual_bins == 0 || bin_count <= 0) {
        int limit = n - 3 * stride;
        if (limit <= 0) {
            return 0;
        }

        int count = (limit + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        int idx = 0;
        for (; idx + (int)vlmax <= count; idx += (int)vlmax) {
            size_t vl = vlmax;
            const int32_t *base = (const int32_t *)(arr + idx * stride);

            vint32m1_t v0 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1(base + stride, byte_stride, vl);
            vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 2 * stride, byte_stride, vl);
            vint32m1_t v3 = __riscv_vlse32_v_i32m1(base + 3 * stride, byte_stride, vl);

            vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vint32m1_t vhit = __riscv_vadd_vx_i32m1_m(meq, vzero, 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vhit, vl);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        int32_t matches = 0;
        __riscv_vse32_v_i32m1(&matches, vred, vl1);

        for (; idx < count; ++idx) {
            int i = idx * stride;
            int sum = arr[i] + arr[i + stride] + arr[i + 2 * stride] + arr[i + 3 * stride];
            if (sum == target) {
                matches++;
            }
        }
        return (int)matches;
    }

    int matches = 0;

    for (int lane = 0; lane < stride; ++lane) {
        int local_idx = 0;
        for (int i = lane; i + 3 * stride < n; i += stride) {
            const int *p = arr + i;
            int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
            int diff = sum - target;
            int bin = (lane + local_idx) % bin_count;

            if (diff == 0) {
                matches++;
                residual_bins[bin] += 1;
            } else if (diff > 0) {
                residual_bins[bin] -= diff;
            } else {
                residual_bins[bin] += -diff;
            }

            local_idx++;
        }
    }

    return matches;
}
