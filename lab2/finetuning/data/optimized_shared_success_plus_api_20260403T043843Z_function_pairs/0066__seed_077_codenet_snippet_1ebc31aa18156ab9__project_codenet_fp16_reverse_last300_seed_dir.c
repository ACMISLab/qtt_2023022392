/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0066
 * Dataset record id: seed_077_codenet_snippet_1ebc31aa18156ab9
 * sample_id: seed_077_codenet_snippet_1ebc31aa18156ab9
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
int seed_fn_077_codenet_snip(
    int N,
    const _Float16 *restrict S,
    const _Float16 *restrict C,
    const _Float16 *restrict F,
    float *restrict ans)
{
    for (int i = 0; i < N; ++i) {
        ans[i] = 0.0f;
    }

    for (int i = 0; i < N - 1; ++i) {
        float time = (float)S[i] + (float)C[i];
        for (int j = i + 1; j < N - 1; ++j) {
            float sj = (float)S[j];
            float cj = (float)C[j];
            float fj = (float)F[j];
            if (time < sj) {
                time = sj + cj;
            } else {
                if (fj <= 0.0f) {
                    fj = 1.0f;
                }
                float delta = time - sj;
                int k = (int)(delta / fj);
                if ((float)k * fj < delta) {
                    ++k;
                }
                time = sj + (float)k * fj + cj;
            }
        }
        ans[i] = time;
    }

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += ans[i];
    }
    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_077_codenet_snip(
    int N,
    const _Float16 *restrict S,
    const _Float16 *restrict C,
    const _Float16 *restrict F,
    float *restrict ans)
{
    if (N <= 0) return 0;

    const int n_out = N - 1;
    int base = 0;
    while (base < n_out) {
        size_t vl16 = __riscv_vsetvl_e16m2((size_t)(n_out - base));

        vfloat16m2_t vs16 = __riscv_vle16_v_f16m2(S + base, vl16);
        vfloat16m2_t vc16 = __riscv_vle16_v_f16m2(C + base, vl16);
        vfloat32m4_t vs = __riscv_vfwcvt_f_f_v_f32m4(vs16, vl16);
        vfloat32m4_t vc = __riscv_vfwcvt_f_f_v_f32m4(vc16, vl16);

        size_t vl = __riscv_vsetvl_e32m4(vl16);
        vfloat32m4_t vtime = __riscv_vfadd_vv_f32m4(vs, vc, vl);

        vuint32m4_t vidx = __riscv_vid_v_u32m4(vl);
        vidx = __riscv_vadd_vx_u32m4(vidx, (unsigned)base, vl);

        for (int j = base + 1; j < n_out; ++j) {
            float sj = (float)S[j];
            float cj = (float)C[j];
            float fj = (float)F[j];

            vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vidx, (unsigned)j, vl);
            if (__riscv_vcpop_m_b8(m_active, vl) == 0) continue;

            vbool8_t m_lt = __riscv_vmflt_vf_f32m4_b8(vtime, sj, vl);
            vbool8_t m_case1 = __riscv_vmand_mm_b8(m_active, m_lt, vl);

            float base_t = sj + cj;
            vfloat32m4_t vbase_t = __riscv_vfmv_v_f_f32m4(base_t, vl);
            vtime = __riscv_vmerge_vvm_f32m4(vtime, vbase_t, m_case1, vl);

            vbool8_t m_else = __riscv_vmand_mm_b8(m_active, __riscv_vmnot_m_b8(m_lt, vl), vl);
            if (__riscv_vcpop_m_b8(m_else, vl) == 0) continue;

            if (fj <= 0.0f) fj = 1.0f;

            vfloat32m4_t vdelta = __riscv_vfsub_vf_f32m4(vtime, sj, vl);
            vfloat32m4_t vq = __riscv_vfdiv_vf_f32m4(vdelta, fj, vl);
            vint32m4_t vk = __riscv_vfcvt_rtz_x_f_v_i32m4(vq, vl);

            vfloat32m4_t vk_f = __riscv_vfcvt_f_x_v_f32m4(vk, vl);
            vfloat32m4_t vprod = __riscv_vfmul_vf_f32m4(vk_f, fj, vl);

            vbool8_t m_inc = __riscv_vmflt_vv_f32m4_b8(vprod, vdelta, vl);
            m_inc = __riscv_vmand_mm_b8(m_else, m_inc, vl);
            if (__riscv_vcpop_m_b8(m_inc, vl)) {
                vint32m4_t vk1 = __riscv_vadd_vx_i32m4(vk, 1, vl);
                vk = __riscv_vmerge_vvm_i32m4(vk, vk1, m_inc, vl);
                vk_f = __riscv_vfcvt_f_x_v_f32m4(vk, vl);
            }

            vfloat32m4_t vterm = __riscv_vfmul_vf_f32m4(vk_f, fj, vl);
            vfloat32m4_t vnew = __riscv_vfadd_vv_f32m4(vterm, vbase_t, vl);
            vtime = __riscv_vmerge_vvm_f32m4(vtime, vnew, m_else, vl);
        }

        __riscv_vse32_v_f32m4(ans + base, vtime, vl);
        base += (int)vl;
    }

    ans[N - 1] = 0.0f;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) sum += ans[i];
    return (int)sum;
}
