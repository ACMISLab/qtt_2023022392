/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0035
 * Dataset record id: seed_039_codenet_snippet_ed0e0ed4e36585dd
 * sample_id: seed_039_codenet_snippet_ed0e0ed4e36585dd
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_039_codenet_snip(const _Float16 *restrict a_in, int n, _Float16 *restrict a_out) {
    if (n <= 0) {
        return 0;
    }

    float last = (float)a_in[n - 1];
    int near_last = 0;
    int other = 0;
    for (int i = 0; i < n; ++i) {
        float ai = (float)a_in[i];
        if (ai > last - 1.5f && ai < last - 0.5f) {
            a_out[i] = (_Float16)(ai - 1.0f);
            ++near_last;
        } else {
            a_out[i] = (_Float16)ai;
            ++other;
        }
    }

    float adjusted = last - (float)near_last;
    a_out[n - 1] = (_Float16)adjusted;
    if (near_last == 0 && adjusted > (float)n - 1.5f && adjusted < (float)n - 0.5f) {
        return 1;
    }
    return other;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_039_codenet_snip(const _Float16 *restrict a_in, int n, _Float16 *restrict a_out)
{
    if (n <= 0) {
        return 0;
    }

    const float last = (float)a_in[n - 1];
    const float low = last - 1.5f;
    const float high = last - 0.5f;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vuint32m4_t vcnt = __riscv_vmv_v_x_u32m4(0u, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(n - i));

        vfloat16m2_t va16 = __riscv_vle16_v_f16m2(a_in + i, vl);
        vfloat32m4_t va = __riscv_vfwcvt_f_f_v_f32m4(va16, vl);

        vbool8_t mgt = __riscv_vmfgt_vf_f32m4_b8(va, low, vl);
        vbool8_t mlt = __riscv_vmflt_vf_f32m4_b8(va, high, vl);
        vbool8_t m = __riscv_vmand_mm_b8(mgt, mlt, vl);

        vfloat32m4_t vsub = __riscv_vfsub_vf_f32m4(va, 1.0f, vl);
        vfloat32m4_t vres = __riscv_vmerge_vvm_f32m4(va, vsub, m, vl);

        vfloat16m2_t vout16 = __riscv_vfncvt_f_f_w_f16m2(vres, vl);
        __riscv_vse16_v_f16m2(a_out + i, vout16, vl);

        vuint32m4_t vone = __riscv_vmv_v_x_u32m4(1u, vl);
        vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0u, vl);
        vuint32m4_t vmask01 = __riscv_vmerge_vvm_u32m4(vzero, vone, m, vl);
        vcnt = __riscv_vadd_vv_u32m4(vcnt, vmask01, vl);

        i += (int)vl;
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vcnt, vinit, vlmax);
    uint32_t near_last_u = __riscv_vmv_x_s_u32m1_u32(vred);
    int near_last = (int)near_last_u;

    float adjusted = last - (float)near_last;
    a_out[n - 1] = (_Float16)adjusted;
    if (near_last == 0 && adjusted > (float)n - 1.5f && adjusted < (float)n - 0.5f) {
        return 1;
    }
    return n - near_last;
}
