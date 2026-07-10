/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0573
 * Dataset record id: teacher::codenet_32c22e8eec7bc4dc_variant_a::grounded_direct_v1
 * sample_id: codenet_32c22e8eec7bc4dc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
float build_weighted_diagonal_map(const float *values, float *matrix, int n, int row_stride, float min_row_sum) {
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        float *row = matrix + i * row_stride;
        float row_sum = 0.0f;

        for (int j = 0; j < n; ++j) {
            float v;
            if (i == j) {
                v = values[i];
            } else if ((j & 1) == 0) {
                v = 0.25f * (values[i] - values[j]);
            } else {
                v = -0.125f * (values[i] + values[j]);
            }

            row[j] = v;
            if ((j % 3) == 0) {
                row_sum += v;
            } else {
                row_sum += 0.5f * v;
            }
        }

        if (row_sum < min_row_sum) {
            row[i] += (min_row_sum - row_sum);
            row_sum = min_row_sum;
        }

        total += row_sum;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float build_weighted_diagonal_map(const float *values, float *matrix, int n, int row_stride, float min_row_sum)
{
    float total = 0.0f;

    if (n <= 0) {
        return total;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    vuint32m4_t vthree = __riscv_vmv_v_x_u32m4(3u, vlmax);

    float sum_all_lanes[vlmax];
    float sum_mod0_lanes[vlmax];

    for (int i = 0; i < n; ++i) {
        float *row = matrix + (int64_t)i * (int64_t)row_stride;
        float vi = values[i];

        vfloat32m4_t vvi = __riscv_vfmv_v_f_f32m4(vi, vlmax);
        vfloat32m4_t vsum_all = vzero;
        vfloat32m4_t vsum_mod0 = vzero;

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));

            vfloat32m4_t vj = __riscv_vle32_v_f32m4(values + j, vl);

            vfloat32m4_t vdiff = __riscv_vfsub_vv_f32m4(vvi, vj, vl);
            vfloat32m4_t veven = __riscv_vfmul_vf_f32m4(vdiff, 0.25f, vl);

            vfloat32m4_t vadd = __riscv_vfadd_vv_f32m4(vvi, vj, vl);
            vfloat32m4_t vodd = __riscv_vfmul_vf_f32m4(vadd, -0.125f, vl);

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vindex = __riscv_vadd_vx_u32m4(vid, (uint32_t)j, vl);
            vuint32m4_t vpar = __riscv_vand_vx_u32m4(vindex, 1u, vl);
            vbool8_t m_odd = __riscv_vmsne_vx_u32m4_b8(vpar, 0u, vl);

            vfloat32m4_t vval = __riscv_vmerge_vvm_f32m4(veven, vodd, m_odd, vl);

            vbool8_t m_diag = __riscv_vmseq_vx_u32m4_b8(vindex, (uint32_t)i, vl);
            vval = __riscv_vmerge_vvm_f32m4(vval, vvi, m_diag, vl);

            __riscv_vse32_v_f32m4(row + j, vval, vl);

            vsum_all = __riscv_vfadd_vv_f32m4(vsum_all, vval, vl);

            vuint32m4_t vrem = __riscv_vremu_vv_u32m4(vindex, vthree, vl);
            vbool8_t m_mod0 = __riscv_vmseq_vx_u32m4_b8(vrem, 0u, vl);
            vfloat32m4_t vmod0_val = __riscv_vmerge_vvm_f32m4(vzero, vval, m_mod0, vl);
            vsum_mod0 = __riscv_vfadd_vv_f32m4(vsum_mod0, vmod0_val, vl);

            j += (int)vl;
        }

        __riscv_vse32_v_f32m4(sum_all_lanes, vsum_all, vlmax);
        __riscv_vse32_v_f32m4(sum_mod0_lanes, vsum_mod0, vlmax);

        float sum_all = 0.0f;
        float sum_mod0 = 0.0f;
        for (size_t lane = 0; lane < vlmax; ++lane) {
            sum_all += sum_all_lanes[lane];
            sum_mod0 += sum_mod0_lanes[lane];
        }

        float row_sum = 0.5f * sum_all + 0.5f * sum_mod0;
        if (row_sum < min_row_sum) {
            row[i] += (min_row_sum - row_sum);
            row_sum = min_row_sum;
        }

        total += row_sum;
    }

    return total;
}
