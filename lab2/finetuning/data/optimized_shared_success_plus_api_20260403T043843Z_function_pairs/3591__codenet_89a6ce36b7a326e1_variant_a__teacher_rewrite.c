/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3591
 * Dataset record id: teacher::codenet_89a6ce36b7a326e1_variant_a::grounded_direct_v1
 * sample_id: codenet_89a6ce36b7a326e1_variant_a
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
int count_target_quadruples_strided(const int *x, int len, int stride, int target, int *usage) {
    if (x == 0 || usage == 0 || len < 4 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        usage[i] = 0;
    }

    int matches = 0;
    for (int i = 0; i < len - 3; ++i) {
        int xi = x[i * stride];
        for (int j = i + 1; j < len - 2; ++j) {
            int xij = xi + x[j * stride];
            for (int k = j + 1; k < len - 1; ++k) {
                int xijk = xij + x[k * stride];
                for (int l = k + 1; l < len; ++l) {
                    int sum = xijk + x[l * stride];
                    if (sum == target) {
                        ++matches;
                        ++usage[i];
                        ++usage[j];
                        ++usage[k];
                        ++usage[l];
                    } else if (sum < target) {
                        usage[l] -= 1;
                    } else {
                        usage[i] -= 1;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_quadruples_strided(const int *x, int len, int stride, int target, int *usage)
{
    if (x == 0 || usage == 0 || len < 4 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    while (idx < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(usage + idx), vz, vl);
        idx += (int)vl;
    }

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len - 3; ++i) {
        int xi = x[i * stride];
        for (int j = i + 1; j < len - 2; ++j) {
            int xij = xi + x[j * stride];
            for (int k = j + 1; k < len - 1; ++k) {
                int xijk = xij + x[k * stride];
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(len - (k + 1)));
                vint32m1_t veq_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vgt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

                int l = k + 1;
                while (l < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - l));
                    vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + l * stride), byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vx, xijk, vl);

                    vbool32_t is_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t is_lt = __riscv_vmslt_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t is_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);

                    vint32m1_t vusage = __riscv_vle32_v_i32m1((const int32_t *)(usage + l), vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vinc_eq = __riscv_vmerge_vxm_i32m1(vzero, 1, is_eq, vl);
                    vint32m1_t vinc_lt = __riscv_vmerge_vxm_i32m1(vzero, -1, is_lt, vl);
                    vusage = __riscv_vadd_vv_i32m1(vusage, vinc_eq, vl);
                    vusage = __riscv_vadd_vv_i32m1(vusage, vinc_lt, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(usage + l), vusage, vl);

                    veq_acc = __riscv_vadd_vv_i32m1(veq_acc, vinc_eq, vl);
                    vint32m1_t vinc_gt = __riscv_vmerge_vxm_i32m1(vzero, 1, is_gt, vl);
                    vgt_acc = __riscv_vadd_vv_i32m1(vgt_acc, vinc_gt, vl);

                    l += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred_eq = __riscv_vredsum_vs_i32m1_i32m1(veq_acc, vzero, vlmax);
                int eq_count = __riscv_vmv_x_s_i32m1_i32(vred_eq);
                vint32m1_t vred_gt = __riscv_vredsum_vs_i32m1_i32m1(vgt_acc, vzero, vlmax);
                int gt_count = __riscv_vmv_x_s_i32m1_i32(vred_gt);

                matches += eq_count;
                usage[i] += eq_count - gt_count;
                usage[j] += eq_count;
                usage[k] += eq_count;
            }
        }
    }

    return matches;
}
