/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0128
 * Dataset record id: seed_144_codenet_snippet_ca2c21c460a45d9d
 * sample_id: seed_144_codenet_snippet_ca2c21c460a45d9d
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
float seed_fn_144_codenet_snip(int n, const _Float16 *restrict a) {
    if (n <= 0) {
        return 0.0f;
    }
    float zero = 1.0f;
    float one = 0.0f;
    for (int i = 0; i < n; ++i) {
        float pi = (float)a[i];
        float next_one = one * (1.0f - pi) + zero * pi;
        zero *= 1.0f - pi;
        one = next_one;
    }
    return one;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_144_codenet_snip(int n, const _Float16 *restrict a) {
    if (n <= 0) {
        return 0.0f;
    }
    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    vfloat32m8_t vones = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);
    vfloat32m8_t vacc_prod = vones;
    vfloat32m8_t vacc_sum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    const _Float16 *ptr = a;
    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e16m4((size_t)remaining);
        vfloat16m4_t vah = __riscv_vle16_v_f16m4(ptr, vl);
        vfloat32m8_t va32 = __riscv_vfwcvt_f_f_v_f32m8(vah, vl);
        vfloat32m8_t vq = __riscv_vfsub_vv_f32m8(vones, va32, vl);

        vfloat32m8_t vratio = __riscv_vfdiv_vv_f32m8(va32, vq, vl);
        vacc_sum = __riscv_vfadd_vv_f32m8(vacc_sum, vratio, vl);
        vacc_prod = __riscv_vfmul_vv_f32m8(vacc_prod, vq, vl);

        ptr += vl;
        remaining -= (int)vl;
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc_sum, v0, vlmax);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vsum);

    size_t vlred = vlmax;
    vfloat32m8_t vprod = vacc_prod;
    while (vlred > 1) {
        size_t half = vlred >> 1;
        vfloat32m8_t vshift = __riscv_vslidedown_vx_f32m8(vprod, half, vlred);
        vprod = __riscv_vfmul_vv_f32m8(vprod, vshift, half);
        vlred = half;
    }

    float prod;
    __riscv_vse32_v_f32m8(&prod, vprod, 1);
    return prod * sum;
}
