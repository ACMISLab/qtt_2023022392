/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0041
 * Dataset record id: seed_050_codenet_snippet_ff5a77056ebee0e5
 * sample_id: seed_050_codenet_snippet_ff5a77056ebee0e5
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
int seed_fn_050_codenet_snip(
    int N,
    const int *restrict T,
    const int *restrict V,
    int *restrict vMax,
    const _Float16 *restrict gate
) {
    int now = 0;
    for (int i = 0; i < N; i++) {
        int next = now + T[i] * 2;
        for (int t = now; t <= next; t++) {
            float cap = (float)V[i] + 0.5f * (float)gate[t];
            if ((float)vMax[t] > cap) {
                vMax[t] = (int)(cap >= 0.0f ? cap + 0.5f : cap - 0.5f);
            }
        }
        now = next;
    }
    return now;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_050_codenet_snip(
    int N,
    const int *restrict T,
    const int *restrict V,
    int *restrict vMax,
    const _Float16 *restrict gate
) {
    int now = 0;
    for (int i = 0; i < N; i++) {
        int next = now + T[i] * 2;
        float v_i = (float)V[i];

        int t = now;
        while (t <= next) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(next - t + 1));

            vint32m1_t v_old = __riscv_vle32_v_i32m1(&vMax[t], vl);
            vfloat32m1_t v_old_f = __riscv_vfcvt_f_x_v_f32m1(v_old, vl);

            vfloat16mf2_t vgate_h = __riscv_vle16_v_f16mf2(&gate[t], vl);
            vfloat32m1_t vgate = __riscv_vfwcvt_f_f_v_f32m1(vgate_h, vl);

            vfloat32m1_t vcap = __riscv_vfmv_v_f_f32m1(v_i, vl);
            vcap = __riscv_vfadd_vv_f32m1(vcap, __riscv_vfmul_vf_f32m1(vgate, 0.5f, vl), vl);

            vbool32_t m_upd = __riscv_vmfgt_vv_f32m1_b32(v_old_f, vcap, vl);

            vbool32_t m_pos = __riscv_vmfge_vf_f32m1_b32(vcap, 0.0f, vl);
            vfloat32m1_t v_bias = __riscv_vmerge_vvm_f32m1(
                __riscv_vfmv_v_f_f32m1(-0.5f, vl), __riscv_vfmv_v_f_f32m1(0.5f, vl), m_pos, vl);

            vfloat32m1_t v_biased = __riscv_vfadd_vv_f32m1(vcap, v_bias, vl);
            vint32m1_t v_new = __riscv_vfcvt_rtz_x_f_v_i32m1(v_biased, vl);

            __riscv_vse32_v_i32m1(&vMax[t], __riscv_vmerge_vvm_i32m1(v_old, v_new, m_upd, vl), vl);
            t += (int)vl;
        }

        now = next;
    }
    return now;
}
