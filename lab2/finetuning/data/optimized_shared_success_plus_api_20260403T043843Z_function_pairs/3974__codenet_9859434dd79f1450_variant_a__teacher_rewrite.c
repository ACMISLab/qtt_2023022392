/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3974
 * Dataset record id: teacher::codenet_9859434dd79f1450_variant_a::grounded_direct_v1
 * sample_id: codenet_9859434dd79f1450_variant_a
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
int count_strided_positive_prefix(const int *arr, int n, int stride, int budget, int *final_sum) {
    if (final_sum) {
        *final_sum = 0;
    }
    if (!arr || n <= 0 || stride <= 0 || budget <= 0) {
        return 0;
    }

    int sum = 0;
    int count = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v <= 0) {
            continue;
        }
        if (sum + v > budget) {
            break;
        }
        sum += v;
        count++;
    }

    if (final_sum) {
        *final_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_positive_prefix(const int *arr, int n, int stride, int budget, int *final_sum)
{
    if (final_sum) {
        *final_sum = 0;
    }
    if (!arr || n <= 0 || stride <= 0 || budget <= 0) {
        return 0;
    }

    int sum = 0;
    int count = 0;
    const int total = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t remaining = (size_t)total;
    const int32_t *base = (const int32_t *)arr;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vpos = __riscv_vmax_vx_i32m1(v, 0, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vps = vpos;
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero_i, vps, shift, vl);
            vps = __riscv_vadd_vv_i32m1(vps, shifted, vl);
        }
        vps = __riscv_vadd_vx_i32m1(vps, sum, vl);

        vint32m1_t vps_last = __riscv_vslidedown_vx_i32m1(vps, vl - 1, vl);
        int sum_last = (int)__riscv_vmv_x_s_i32m1_i32(vps_last);

        vuint32m1_t vpc = __riscv_vmv_v_x_u32m1(0, vl);
        vpc = __riscv_vadd_vx_u32m1_m(mpos, vpc, 1u, vl);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(vzero_u, vpc, shift, vl);
            vpc = __riscv_vadd_vv_u32m1(vpc, shifted, vl);
        }
        vpc = __riscv_vadd_vx_u32m1(vpc, (uint32_t)count, vl);

        if (sum_last <= budget) {
            vuint32m1_t vpc_last = __riscv_vslidedown_vx_u32m1(vpc, vl - 1, vl);
            sum = sum_last;
            count = (int)__riscv_vmv_x_s_u32m1_u32(vpc_last);

            base += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remaining -= vl;
            continue;
        }

        vbool32_t mexceed = __riscv_vmsgt_vx_i32m1_b32(vps, budget, vl);
        long idx = __riscv_vfirst_m_b32(mexceed, vl);
        if (idx > 0) {
            vint32m1_t vsum_in = __riscv_vslidedown_vx_i32m1(vps, (size_t)idx - 1, vl);
            vuint32m1_t vcnt_in = __riscv_vslidedown_vx_u32m1(vpc, (size_t)idx - 1, vl);
            sum = (int)__riscv_vmv_x_s_i32m1_i32(vsum_in);
            count = (int)__riscv_vmv_x_s_u32m1_u32(vcnt_in);
        }

        if (final_sum) {
            *final_sum = sum;
        }
        return count;
    }

    if (final_sum) {
        *final_sum = sum;
    }
    return count;
}
