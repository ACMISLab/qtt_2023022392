/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0601
 * Dataset record id: teacher::codenet_15f99ce242482f8c_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_15f99ce242482f8c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int update_increasing_strided_score(const float *x, int n, int stride, int th, int *num, int max_depth, float *best_score) {
    if (!x || !num || !best_score || n <= 0 || stride <= 0 || th < 0 || th >= max_depth) {
        return 0;
    }

    int start = 0;
    if (th > 0) {
        start = num[th - 1] + 1;
        if (start < 0) {
            start = 0;
        }
    }
    if (start >= n) {
        return 0;
    }

    float best = *best_score;
    int improved = 0;

    for (int i = start; i < n; ++i) {
        num[th] = i;

        float sum = 0.0f;
        for (int j = 0; j <= th; ++j) {
            int offset = num[j] * stride;
            float v = x[offset];
            if (v >= 0.0f) {
                sum += v;
            } else {
                sum += 0.25f * v;
            }
        }

        if (sum > best) {
            best = sum;
            improved++;
        }
    }

    *best_score = best;
    return improved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_increasing_strided_score(const float *x, int n, int stride, int th, int *num, int max_depth, float *best_score)
{
    if (!x || !num || !best_score || n <= 0 || stride <= 0 || th < 0 || th >= max_depth) {
        return 0;
    }

    int start = 0;
    if (th > 0) {
        start = num[th - 1] + 1;
        if (start < 0) {
            start = 0;
        }
    }
    if (start >= n) {
        return 0;
    }

    float best = *best_score;
    int improved = 0;
    if (best != best) {
        num[th] = n - 1;
        return 0;
    }

    float prefix = 0.0f;
    for (int j = 0; j < th; ++j) {
        int offset = num[j] * stride;
        float v = x[offset];
        if (v >= 0.0f) {
            prefix += v;
        } else {
            prefix += 0.25f * v;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    int i = start;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int base_index = i * stride;

        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x + base_index, byte_stride, vl);
        vfloat32m1_t vx_scaled = __riscv_vfmul_vf_f32m1(vx, 0.25f, vl);
        vbool32_t m_pos = __riscv_vmfge_vf_f32m1_b32(vx, 0.0f, vl);
        vfloat32m1_t vsel = __riscv_vmerge_vvm_f32m1(vx_scaled, vx, m_pos, vl);
        vfloat32m1_t vsum = __riscv_vfadd_vf_f32m1(vsel, prefix, vl);

        vfloat32m1_t vneg_inf = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vl);
        vfloat32m1_t vpmax = vsum;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vfloat32m1_t vsh = __riscv_vslideup_vx_f32m1(vneg_inf, vpmax, offset, vl);
            vpmax = __riscv_vfmax_vv_f32m1(vpmax, vsh, vl);
        }

        vfloat32m1_t vbest = __riscv_vfmax_vf_f32m1(vpmax, best, vl);
        vfloat32m1_t vbest_shift = __riscv_vslideup_vx_f32m1(__riscv_vfmv_v_f_f32m1(best, vl), vbest, 1, vl);
        vbool32_t m_inc = __riscv_vmfgt_vv_f32m1_b32(vbest, vbest_shift, vl);
        improved += (int)__riscv_vcpop_m_b32(m_inc, vl);

        vfloat32m1_t vlast = __riscv_vslidedown_vx_f32m1(vbest, vl - 1, vl);
        best = __riscv_vfmv_f_s_f32m1_f32(vlast);

        i += (int)vl;
    }

    num[th] = n - 1;
    *best_score = best;
    return improved;
}
