/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0220
 * Dataset record id: seed_238_codenet_snippet_dd639880f794008d
 * sample_id: seed_238_codenet_snippet_dd639880f794008d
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
float seed_fn_238_codenet_snip(const _Float16 *restrict in, int n, _Float16 *restrict fact_out) {
    fact_out[0] = (_Float16)1.0f;
    for (int i = 1; i < 10; ++i) {
        float prev = (float)fact_out[i - 1];
        fact_out[i] = (_Float16)(prev * (float)i);
    }
    float ans = 0.0f;
    int limit = n < 10 ? n : 10;
    for (int i = 0; i < limit; ++i) {
        float v = (float)in[i];
        float f = (float)fact_out[i];
        ans += v * f;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_238_codenet_snip(const _Float16 *restrict in, int n, _Float16 *restrict fact_out) {
    fact_out[0] = (_Float16)1.0f;
    for (int i = 1; i < 10; ++i) {
        float prev = (float)fact_out[i - 1];
        float val = prev * (float)i;
        if (val > 65504.0f) {
            val = 65504.0f;
        }
        fact_out[i] = (_Float16)val;
    }
    int limit = n < 10 ? n : 10;
    if (limit <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vfloat16mf2_t vin_h = __riscv_vle16_v_f16mf2(in + i, vl);
        vfloat16mf2_t vfact_h = __riscv_vle16_v_f16mf2(fact_out + i, vl);
        vfloat32m1_t vin = __riscv_vfwcvt_f_f_v_f32m1(vin_h, vl);
        vfloat32m1_t vfact = __riscv_vfwcvt_f_f_v_f32m1(vfact_h, vl);
        vfloat32m1_t prod = __riscv_vfmul_vv_f32m1(vin, vfact, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, prod, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
