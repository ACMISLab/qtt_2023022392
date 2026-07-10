/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3593
 * Dataset record id: teacher::codenet_89c2e4bf9321e9e8_variant_a::grounded_direct_v1
 * sample_id: codenet_89c2e4bf9321e9e8_variant_a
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
int count_strided_quadruple_score(const int *data, int len, int stride, int target) {
    if (data == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    for (int i = 0; i < len; i += stride) {
        int sum_i = data[i];
        for (int j = i + stride; j < len; j += stride) {
            int sum_ij = sum_i + data[j];
            for (int k = j + stride; k < len; k += stride) {
                int sum_ijk = sum_ij + data[k];
                for (int l = k + stride; l < len; l += stride) {
                    int total = sum_ijk + data[l];
                    if (total == target) {
                        score += 3;
                    } else if (total < target && (target - total) <= stride) {
                        score += 1;
                    }
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_score(const int *data, int len, int stride, int target)
{
    if (data == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len; i += stride) {
        int sum_i = data[i];
        for (int j = i + stride; j < len; j += stride) {
            int sum_ij = sum_i + data[j];
            for (int k = j + stride; k < len; k += stride) {
                int sum_ijk = sum_ij + data[k];
                int l = k + stride;
                while (l < len) {
                    int remaining = ((len - 1 - l) / stride) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + l, byte_stride, vl);
                    vint32m1_t vtotal = __riscv_vadd_vx_i32m1(vdata, sum_ijk, vl);

                    vbool32_t is_eq = __riscv_vmseq_vx_i32m1_b32(vtotal, target, vl);
                    size_t eq_cnt = __riscv_vcpop_m_b32(is_eq, vl);

                    vbool32_t is_lt_target = __riscv_vmslt_vx_i32m1_b32(vtotal, target, vl);
                    vbool32_t is_lt_low = __riscv_vmslt_vx_i32m1_b32(vtotal, target - stride, vl);
                    vbool32_t is_ge_low = __riscv_vmnot_m_b32(is_lt_low, vl);
                    vbool32_t in_range = __riscv_vmand_mm_b32(is_lt_target, is_ge_low, vl);
                    size_t range_cnt = __riscv_vcpop_m_b32(in_range, vl);

                    score += (int)(eq_cnt * 3u + range_cnt);

                    l += (int)vl * stride;
                }
            }
        }
    }

    return score;
}
