/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0210
 * Dataset record id: seed_228_codenet_snippet_c4f900b2ede071fd
 * sample_id: seed_228_codenet_snippet_c4f900b2ede071fd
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
float seed_fn_228_codenet_snip(const _Float16 *restrict in, _Float16 *restrict a, int n) {
    long long fact = 1;
    for (int i = 0; i < n; i++) {
        a[i] = (_Float16)(i + 1);
    }
    for (int i = 2; i <= n; i++) {
        fact *= i;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += (float)in[i] * (float)a[i];
    }
    if (fact == 0) return sum;
    return sum / (float)fact;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_228_codenet_snip(const _Float16 *restrict in, _Float16 *restrict a, int n) {
    long long fact = 1;
    for (int i = 0; i < n; i++) {
        a[i] = (_Float16)(i + 1);
    }
    for (int i = 2; i <= n; i++) {
        fact *= i;
    }
    size_t n_s = (n <= 0) ? 0u : (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat16mf2_t vzero16 = __riscv_vfmv_v_f_f16mf2((_Float16)0.0f, vlmax);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (size_t idx = 0; idx < n_s; idx += vlmax) {
        size_t remaining = n_s - idx;
        vbool32_t mask_n =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vfloat16mf2_t vin16 =
            __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, in + idx, vlmax);
        vfloat16mf2_t va16 =
            __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, a + idx, vlmax);

        vfloat32m1_t vin32 = __riscv_vfwcvt_f_f_v_f32m1(vin16, vlmax);
        vfloat32m1_t va32 = __riscv_vfwcvt_f_f_v_f32m1(va16, vlmax);
        vfloat32m1_t prod = __riscv_vfmul_vv_f32m1(vin32, va32, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, prod, vlmax);
    }

    vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero32, vlmax);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    if (fact == 0) return sum;
    return sum / (float)fact;
}
