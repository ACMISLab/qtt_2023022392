/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2230
 * Dataset record id: teacher::codenet_50bc9ec053fa0131_variant_a::grounded_direct_v1
 * sample_id: codenet_50bc9ec053fa0131_variant_a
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
int rebalance_strided_gaps(int *array, int size, int stride, int max_gap) {
    if (size <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (max_gap < 0) {
        max_gap = 0;
    }

    int total_adjustment = 0;
    for (int pass = 0; pass < size - 1; ++pass) {
        int changed = 0;
        for (int j = size - 1; j >= stride; --j) {
            int left = j - stride;
            int gap = array[j] - array[left];
            if (gap > max_gap) {
                int adjust = (gap - max_gap + 1) / 2;
                array[j] -= adjust;
                array[left] += adjust;
                total_adjustment += adjust;
                changed = 1;
            }
        }
        if (!changed) {
            break;
        }
    }

    return total_adjustment;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_gaps(int *array, int size, int stride, int max_gap)
{
    if (size <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (max_gap < 0) {
        max_gap = 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int pass = 0; pass < size - 1; ++pass) {
        int changed = 0;
        int max_k = (size - 1) / stride;

        for (int k = max_k; k >= 1; --k) {
            int base_right = k * stride;
            int base_left = base_right - stride;
            int limit = stride;
            int available = size - base_right;
            if (available < limit) {
                limit = available;
            }
            if (limit <= 0) {
                continue;
            }

            for (int r = 0; r < limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - r));

                vint32m1_t vright =
                    __riscv_vle32_v_i32m1((const int32_t *)(array + base_right + r), vl);
                vint32m1_t vleft =
                    __riscv_vle32_v_i32m1((const int32_t *)(array + base_left + r), vl);

                vint32m1_t vgap = __riscv_vsub_vv_i32m1(vright, vleft, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vgap, max_gap, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vgap, max_gap, vl);
                vint32m1_t vdiff1 = __riscv_vadd_vx_i32m1(vdiff, 1, vl);
                vint32m1_t vshift = __riscv_vsra_vx_i32m1(vdiff1, 1, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vzero, vshift, m_gt, vl);

                vright = __riscv_vsub_vv_i32m1(vright, vadj, vl);
                vleft = __riscv_vadd_vv_i32m1(vleft, vadj, vl);

                __riscv_vse32_v_i32m1((int32_t *)(array + base_right + r), vright, vl);
                __riscv_vse32_v_i32m1((int32_t *)(array + base_left + r), vleft, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, vadj, vl);

                if (!changed) {
                    changed = (__riscv_vcpop_m_b32(m_gt, vl) != 0);
                }

                r += (int)vl;
            }
        }

        if (!changed) {
            break;
        }
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return (int)sum;
}
