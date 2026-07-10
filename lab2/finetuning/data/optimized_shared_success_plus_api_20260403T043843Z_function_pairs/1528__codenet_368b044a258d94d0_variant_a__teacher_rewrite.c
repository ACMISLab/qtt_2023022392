/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1528
 * Dataset record id: teacher::codenet_368b044a258d94d0_variant_a::grounded_direct_v1
 * sample_id: codenet_368b044a258d94d0_variant_a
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
int reorder_stride_and_reduce(const int *src, int *dst, int n, int stride, int rounds) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        dst[i * stride] = src[i * stride];
    }

    int penalty = 0;
    int max_rounds = rounds < (n - 1) ? rounds : (n - 1);
    for (int r = 0; r < max_rounds; ++r) {
        int start = r & 1;
        for (int i = start; i + 1 < n; i += 2) {
            int left_idx = i * stride;
            int right_idx = (i + 1) * stride;
            int left = dst[left_idx];
            int right = dst[right_idx];

            if (left > right) {
                dst[left_idx] = right;
                dst[right_idx] = left;
                penalty += left - right;
            } else if (right - left > 3) {
                dst[right_idx] = right - 1;
                penalty += 1;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = dst[i * stride];
        if (v > 0) {
            sum += v;
        }
    }

    return sum - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reorder_stride_and_reduce(const int *src, int *dst, int n, int stride, int rounds)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *srcp = src32 + (ptrdiff_t)i * (ptrdiff_t)stride;
        int32_t *dstp = dst32 + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(srcp, byte_stride, vl);
        __riscv_vsse32_v_i32m1(dstp, byte_stride, vs, vl);
        i += (int)vl;
    }

    int penalty = 0;
    int max_rounds = rounds < (n - 1) ? rounds : (n - 1);
    for (int r = 0; r < max_rounds; ++r) {
        int start = r & 1;
        for (int i = start; i + 1 < n; i += 2) {
            int left_idx = i * stride;
            int right_idx = (i + 1) * stride;
            int left = (int)dst32[left_idx];
            int right = (int)dst32[right_idx];

            if (left > right) {
                dst32[left_idx] = (int32_t)right;
                dst32[right_idx] = (int32_t)left;
                penalty += left - right;
            } else if (right - left > 3) {
                dst32[right_idx] = (int32_t)(right - 1);
                penalty += 1;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int32_t *dstp = dst32 + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(dstp, byte_stride, vl);

        vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(vzero, 1, pos, vl);
        vint32m1_t vsel = __riscv_vmul_vv_i32m1(vs, vmask, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return sum - penalty;
}
