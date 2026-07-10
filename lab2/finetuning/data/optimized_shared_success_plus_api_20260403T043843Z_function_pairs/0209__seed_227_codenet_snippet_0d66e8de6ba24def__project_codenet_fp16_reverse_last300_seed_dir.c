/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0209
 * Dataset record id: seed_227_codenet_snippet_0d66e8de6ba24def
 * sample_id: seed_227_codenet_snippet_0d66e8de6ba24def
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
int seed_fn_227_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict d, int n, long long k, long long mid) {
    long long cnt = 0;
    for (int i = 0; i < n; i++) {
        float av = (float)a[i];
        float dv = (float)d[i];
        float prod = av * dv;
        if (dv > 0.0f && prod > (float)mid) {
            float need = (prod - (float)mid) / dv;
            long long add = (long long)need;
            if ((float)add < need) add++;
            cnt += add;
        }
    }
    return cnt <= k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_227_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict d, int n, long long k, long long mid) {
    float midf = (float)mid;
    size_t n_s = (n <= 0) ? 0u : (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat16mf2_t vzero16 = __riscv_vfmv_v_f_f16mf2((_Float16)0.0f, vlmax);
    vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t idx = 0; idx < n_s; idx += vlmax) {
        size_t remaining = n_s - idx;
        vbool32_t mask_n =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vfloat16mf2_t va16 =
            __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, a + idx, vlmax);
        vfloat16mf2_t vd16 =
            __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, d + idx, vlmax);

        vfloat32m1_t va32 = __riscv_vfwcvt_f_f_v_f32m1(va16, vlmax);
        vfloat32m1_t vd32 = __riscv_vfwcvt_f_f_v_f32m1(vd16, vlmax);
        vfloat32m1_t prod = __riscv_vfmul_vv_f32m1(va32, vd32, vlmax);

        vbool32_t mask_d_pos = __riscv_vmfgt_vf_f32m1_b32(vd32, 0.0f, vlmax);
        vbool32_t mask_prod_gt = __riscv_vmfgt_vf_f32m1_b32(prod, midf, vlmax);
        vbool32_t mask_valid = __riscv_vmand_mm_b32(mask_n, mask_d_pos, vlmax);
        mask_valid = __riscv_vmand_mm_b32(mask_valid, mask_prod_gt, vlmax);

        vfloat32m1_t diff = __riscv_vfsub_vf_f32m1(prod, midf, vlmax);
        vfloat32m1_t need =
            __riscv_vfdiv_vv_f32m1_tumu(mask_valid, vzero32, diff, vd32, vlmax);

        vint64m2_t add = __riscv_vfwcvt_rtz_x_f_v_i64m2(need, vlmax);
        vfloat32m1_t addf = __riscv_vfncvt_f_x_w_f32m1(add, vlmax);
        vbool32_t mask_inc = __riscv_vmflt_vv_f32m1_b32(addf, need, vlmax);
        mask_inc = __riscv_vmand_mm_b32(mask_valid, mask_inc, vlmax);
        add = __riscv_vadd_vx_i64m2_m(mask_inc, add, 1, vlmax);

        vsum = __riscv_vadd_vv_i64m2(vsum, add, vlmax);
    }

    vint64m1_t vzero_i64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero_i64, vlmax);
    long long cnt = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    return cnt <= k;
}
