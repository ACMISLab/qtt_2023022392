/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0208
 * Dataset record id: seed_226_codenet_snippet_3387409011abe932
 * sample_id: seed_226_codenet_snippet_3387409011abe932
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
int seed_fn_226_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict f, int n, int k) {
    int l = -1;
    int r = 1000000000;
    while (r - l > 1) {
        int mid = (r + l) / 2;
        int sum = 0;
        for (int i = n - 1; i >= 0; i--) {
            int j = n - i - 1;
            float av = (float)a[j];
            float fv = (float)f[i];
            float prod = av * fv;
            if (prod <= (float)mid || fv <= 0.0f) continue;
            float kek = prod - (float)mid;
            int add = (int)(kek / fv);
            if ((float)add * fv < kek) add++;
            sum += add;
        }
        if (sum <= k) r = mid;
        else l = mid;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_226_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict f, int n, int k) {
    int l = -1;
    int r = 1000000000;
    while (r - l > 1) {
        int mid = (r + l) / 2;
        float midf = (float)mid;
        size_t n_s = (n <= 0) ? 0u : (size_t)n;

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vfloat16mf2_t vzero16 = __riscv_vfmv_v_f_f16mf2((_Float16)0.0f, vlmax);
        vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t idx = 0; idx < n_s; idx += vlmax) {
            size_t remaining = n_s - idx;
            vbool32_t mask_n =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vfloat16mf2_t va16 =
                __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, a + idx, vlmax);
            const _Float16 *pf = f + (n_s - 1u - idx);
            vfloat16mf2_t vf16 =
                __riscv_vlse16_v_f16mf2_tumu(mask_n, vzero16, pf, -2, vlmax);

            vfloat32m1_t va32 = __riscv_vfwcvt_f_f_v_f32m1(va16, vlmax);
            vfloat32m1_t vf32 = __riscv_vfwcvt_f_f_v_f32m1(vf16, vlmax);

            vfloat32m1_t prod = __riscv_vfmul_vv_f32m1(va32, vf32, vlmax);

            vbool32_t mask_prod_le = __riscv_vmfle_vf_f32m1_b32(prod, midf, vlmax);
            vbool32_t mask_f_le0 = __riscv_vmfle_vf_f32m1_b32(vf32, 0.0f, vlmax);
            vbool32_t mask_p_ok = __riscv_vmnot_m_b32(mask_prod_le, vlmax);
            vbool32_t mask_f_ok = __riscv_vmnot_m_b32(mask_f_le0, vlmax);

            vbool32_t mask_valid = __riscv_vmand_mm_b32(mask_n, mask_p_ok, vlmax);
            mask_valid = __riscv_vmand_mm_b32(mask_valid, mask_f_ok, vlmax);

            vfloat32m1_t kek = __riscv_vfsub_vf_f32m1(prod, midf, vlmax);

            vfloat32m1_t q =
                __riscv_vfdiv_vv_f32m1_tumu(mask_valid, vzero32, kek, vf32, vlmax);

            vint32m1_t add = __riscv_vfcvt_rtz_x_f_v_i32m1(q, vlmax);
            vfloat32m1_t addf = __riscv_vfcvt_f_x_v_f32m1(add, vlmax);
            vfloat32m1_t mul = __riscv_vfmul_vv_f32m1(addf, vf32, vlmax);

            vbool32_t mask_inc = __riscv_vmflt_vv_f32m1_b32(mul, kek, vlmax);
            mask_inc = __riscv_vmand_mm_b32(mask_valid, mask_inc, vlmax);
            add = __riscv_vadd_vx_i32m1_m(mask_inc, add, 1, vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, add, vlmax);
        }

        vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_i32, vlmax);
        int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        if (sum <= k) r = mid;
        else l = mid;
    }
    return r;
}
