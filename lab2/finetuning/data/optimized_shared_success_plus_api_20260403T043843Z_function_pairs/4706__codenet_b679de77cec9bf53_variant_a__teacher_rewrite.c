/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4706
 * Dataset record id: teacher::codenet_b679de77cec9bf53_variant_a::grounded_direct_v1
 * sample_id: codenet_b679de77cec9bf53_variant_a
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
int filter_strided_prefix_sum(const int *x, int n, int max_stride, int min_mean, int *mask, long long *prefix) {
    if (n <= 0) {
        return 0;
    }
    if (max_stride < 2) {
        max_stride = 2;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int stride = 2; stride <= max_stride && stride <= n; ++stride) {
        long long stride_sum = 0;
        int stride_count = 0;

        for (int j = stride - 1; j < n; j += stride) {
            stride_sum += (long long)x[j];
            stride_count++;
        }

        if (stride_count == 0) {
            continue;
        }

        if (stride_sum < (long long)min_mean * stride_count) {
            for (int j = stride - 1; j < n; j += stride) {
                mask[j] = 0;
            }
        } else {
            for (int j = stride - 1; j < n; j += stride) {
                int base = x[j - (stride - 1)];
                if (x[j] < base) {
                    mask[j] = 0;
                }
            }
        }
    }

    long long running = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            running += (long long)x[i];
            kept++;
        }
        prefix[i] = running;
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_strided_prefix_sum(const int *x, int n, int max_stride, int min_mean, int *mask, long long *prefix)
{
    if (n <= 0) {
        return 0;
    }
    if (max_stride < 2) {
        max_stride = 2;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, ones, vl);
        i += (int)vl;
    }

    for (int stride = 2; stride <= max_stride && stride <= n; ++stride) {
        int start = stride - 1;
        int span = n - start;
        int stride_count = (span + stride - 1) / stride;
        if (stride_count <= 0) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)stride_count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int k = 0; k < stride_count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(stride_count - k));
            const int *px = x + start + k * stride;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(px, byte_stride, vl);
            vint64m2_t vwide = __riscv_vsext_vf2_i64m2(vx, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vwide, vl);
            k += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        long long stride_sum;
        __riscv_vse64_v_i64m1((int64_t *)&stride_sum, vred, 1);

        if (stride_sum < (long long)min_mean * (long long)stride_count) {
            for (int k = 0; k < stride_count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(stride_count - k));
                int *pm = mask + start + k * stride;
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(pm, byte_stride, zeros, vl);
                k += (int)vl;
            }
        } else {
            for (int k = 0; k < stride_count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(stride_count - k));
                const int *pbase = x + k * stride;
                const int *pend = x + start + k * stride;
                int *pm = mask + start + k * stride;

                vint32m1_t vbase = __riscv_vlse32_v_i32m1(pbase, byte_stride, vl);
                vint32m1_t vend = __riscv_vlse32_v_i32m1(pend, byte_stride, vl);
                vint32m1_t vmask_cur = __riscv_vlse32_v_i32m1(pm, byte_stride, vl);
                vbool32_t lt = __riscv_vmslt_vv_i32m1_b32(vend, vbase, vl);
                vint32m1_t vmask_new = __riscv_vmerge_vxm_i32m1(vmask_cur, 0, lt, vl);
                __riscv_vsse32_v_i32m1(pm, byte_stride, vmask_new, vl);

                k += (int)vl;
            }
        }
    }

    long long running = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            running += (long long)x[i];
            kept++;
        }
        prefix[i] = running;
    }

    return kept;
}
