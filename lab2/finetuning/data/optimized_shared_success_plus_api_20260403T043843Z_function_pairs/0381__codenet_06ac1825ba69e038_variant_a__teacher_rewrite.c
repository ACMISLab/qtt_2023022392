/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0381
 * Dataset record id: teacher::codenet_06ac1825ba69e038_variant_a::grounded_direct_v1
 * sample_id: codenet_06ac1825ba69e038_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
double reduce_thresholded_stride(const float *input, int n, int stride,
                                 float threshold, float damp,
                                 float *selected, int *selected_n)
{
    int i;
    int out = 0;
    double sum = 0.0;

    if (selected_n == 0) {
        return 0.0;
    }
    *selected_n = 0;
    if (input == 0 || selected == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    for (i = 0; i < n; ++i) {
        const float *p = input + i * stride;
        float x = p[0];

        if (x >= threshold) {
            float y = x - damp * (float)(out & 1);
            selected[out] = y;
            sum += (double)y;
            ++out;
        } else if ((i % 3) == 0) {
            sum += (double)(x * 0.1f);
        }
    }

    *selected_n = out;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double reduce_thresholded_stride(const float *input, int n, int stride, float threshold, float damp, float *selected, int *selected_n)
{
    int out = 0;
    double sum = 0.0;

    if (selected_n == 0) {
        return 0.0;
    }
    *selected_n = 0;
    if (input == 0 || selected == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = (stride == 1) ? __riscv_vle32_v_f32m1(input + i, vl)
                                        : __riscv_vlse32_v_f32m1(input + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t m_sel = __riscv_vmfge_vf_f32m1_b32(vx, threshold, vl);
        size_t k = __riscv_vcpop_m_b32(m_sel, vl);

        vuint32m1_t vrank = __riscv_viota_m_u32m1(m_sel, vl);
        vuint32m1_t vparity_u =
            __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(vrank, (uint32_t)(out & 1), vl), 1u, vl);
        vfloat32m1_t vparity_f = __riscv_vfcvt_f_xu_v_f32m1(vparity_u, vl);
        vfloat32m1_t vy = __riscv_vfsub_vv_f32m1(vx, __riscv_vfmul_vf_f32m1(vparity_f, damp, vl), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vidx, 3u, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(vmod, 0u, vl);
        vbool32_t m_else = __riscv_vmand_mm_b32(m_mod0, __riscv_vmnot_m_b32(m_sel, vl), vl);

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t velse = __riscv_vmerge_vvm_f32m1(vzero, __riscv_vfmul_vf_f32m1(vx, 0.1f, vl), m_else, vl);
        vfloat32m1_t vcontrib = __riscv_vmerge_vvm_f32m1(velse, vy, m_sel, vl);

        vfloat64m2_t vcontrib64 = __riscv_vfwcvt_f_f_v_f64m2(vcontrib, vl);
        vfloat64m1_t vsum_init = __riscv_vfmv_v_f_f64m1(sum, 1);
        vfloat64m1_t vsum_vec = __riscv_vfredosum_vs_f64m2_f64m1(vcontrib64, vsum_init, vl);
        sum = __riscv_vfmv_f_s_f64m1_f64(vsum_vec);

        if (k) {
            vfloat32m1_t vy_comp = __riscv_vcompress_vm_f32m1(vy, m_sel, vl);
            size_t vl_sel = __riscv_vsetvl_e32m1(k);
            __riscv_vse32_v_f32m1(selected + out, vy_comp, vl_sel);
            out += (int)k;
        }

        i += (int)vl;
    }

    *selected_n = out;
    return sum;
}
