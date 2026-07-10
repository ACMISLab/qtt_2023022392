/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4389
 * Dataset record id: teacher::codenet_a97a4ee955395a9f_variant_a::grounded_direct_v1
 * sample_id: codenet_a97a4ee955395a9f_variant_a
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
int lcm_stride_reduce(const int *src, int *dst, int n, int step_a, int step_b, int stride)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }

    if (step_a <= 0) {
        step_a = 1;
    }
    if (step_b <= 0) {
        step_b = 1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int total = 0;
    while (i < n) {
        int a = step_a;
        int b = step_b;
        int limit = src[i];
        if (limit < 0) {
            limit = -limit;
        }

        while (a != b) {
            while (a < b) {
                a += step_a;
            }
            while (b < a) {
                b += step_b;
            }
        }

        int idx = i;
        int used = 0;
        int sum = 0;
        while (idx < n && used < limit) {
            sum += *(src + idx);
            idx += stride;
            used += 1;
        }

        if (sum >= a) {
            dst[i] = sum - a;
        } else {
            dst[i] = a - sum;
        }
        total += dst[i];
        i += 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lcm_stride_reduce(const int *src, int *dst, int n, int step_a, int step_b, int stride)
{
    if (src == 0 || dst == 0 || n <= 0) {
        return 0;
    }

    if (step_a <= 0) {
        step_a = 1;
    }
    if (step_b <= 0) {
        step_b = 1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int lcm = step_a;
    {
        int b = step_b;
        while (lcm != b) {
            while (lcm < b) {
                lcm += step_a;
            }
            while (b < lcm) {
                b += step_b;
            }
        }
    }
    int total = 0;

    for (int i = 0; i < n; ++i) {
        int limit = src[i];
        if (limit < 0) {
            limit = -limit;
        }

        int sum = 0;
        int remain_n = (n - i + stride - 1) / stride;
        int count = limit < remain_n ? limit : remain_n;
        if (count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            const int32_t *base = (const int32_t *)(src + i);
            size_t remaining = (size_t)count;

            while (remaining >= vl) {
                vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vs, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)stride;
                remaining -= vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vl), vl);
            sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
            while (remaining != 0) {
                sum += *base;
                base += stride;
                remaining--;
            }
        }

        if (sum >= lcm) {
            dst[i] = sum - lcm;
        } else {
            dst[i] = lcm - sum;
        }
        total += dst[i];
    }

    return total;
}
