/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0258
 * Dataset record id: seed_277_codenet_snippet_36f0c0cc044d7520
 * sample_id: seed_277_codenet_snippet_36f0c0cc044d7520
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
int seed_fn_277_codenet_snip(int n, int m, const _Float16 *restrict in)
{
    float ans = 1.0f;
    for (int i = 0; i < m; ++i) {
        float h = (float)in[i];
        ans = ans * (((float)n - (float)i) + 0.125f * h) / ((float)m - (float)i);
    }
    return (int)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_277_codenet_snip(int n, int m, const _Float16 *restrict in)
{
    float ans = 1.0f;
    if (m <= 0) {
        return (int)ans;
    }

    size_t vlmax = __riscv_vsetvl_e32m2((size_t)-1);
    vfloat32m2_t prod = __riscv_vfmv_v_f_f32m2(1.0f, vlmax);

    float fn = (float)n;
    float fm = (float)m;
    for (int i = 0; i < m;) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(m - i));

        vfloat16m1_t h16 = __riscv_vle16_v_f16m1(&in[i], vl);
        vfloat32m2_t h = __riscv_vfwcvt_f_f_v_f32m2(h16, vl);

        vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
        vid = __riscv_vadd_vx_u32m2(vid, (uint32_t)i, vl);
        vfloat32m2_t fidx = __riscv_vfcvt_f_xu_v_f32m2(vid, vl);

        vfloat32m2_t vn = __riscv_vfmv_v_f_f32m2(fn, vl);
        vfloat32m2_t vm = __riscv_vfmv_v_f_f32m2(fm, vl);
        vfloat32m2_t num = __riscv_vfsub_vv_f32m2(vn, fidx, vl);
        vfloat32m2_t den = __riscv_vfsub_vv_f32m2(vm, fidx, vl);

        vfloat32m2_t scaled_h = __riscv_vfmul_vf_f32m2(h, 0.125f, vl);
        num = __riscv_vfadd_vv_f32m2(num, scaled_h, vl);

        vfloat32m2_t term = __riscv_vfdiv_vv_f32m2(num, den, vl);
        prod = __riscv_vfmul_vv_f32m2(prod, term, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m2((size_t)-1);
    for (size_t offset = vlmax >> 1; offset != 0; offset >>= 1) {
        vfloat32m2_t shifted = __riscv_vslidedown_vx_f32m2(prod, offset, vlmax);
        prod = __riscv_vfmul_vv_f32m2(prod, shifted, vlmax);
    }

    ans = __riscv_vfmv_f_s_f32m2_f32(prod);
    return (int)ans;
}
