/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0006
 * Dataset record id: seed_006_codenet_snippet_dd8dbbdae94841fc
 * sample_id: seed_006_codenet_snippet_dd8dbbdae94841fc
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
float seed_fn_006_codenet_snip(const _Float16 *restrict num, int n, int st, int cnt, int sum, float a) {
    float dp_cell = 1.0f;
    int i;
    for (i = st; i < n; i++) {
        float v = (float)num[i];
        float avg = ((float)sum + v) / (float)(cnt + 1);
        if (avg <= a) {
            dp_cell += 1.0f;
        } else {
            break;
        }
    }
    return dp_cell;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_006_codenet_snip(const _Float16 *restrict num, int n, int st, int cnt, int sum, float a) {
    float dp_cell = 1.0f;
    float sumf = (float)sum;
    float denom = (float)(cnt + 1);

    int i = st;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(num + i, vl);
        vfloat32m2_t v = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);

        v = __riscv_vfadd_vf_f32m2(v, sumf, vl);
        v = __riscv_vfdiv_vf_f32m2(v, denom, vl);

        vbool16_t pass = __riscv_vmfle_vf_f32m2_b16(v, a, vl);
        vbool16_t fail = __riscv_vmnot_m_b16(pass, vl);
        long first_fail = __riscv_vfirst_m_b16(fail, vl);
        if (first_fail >= 0) {
            dp_cell += (float)first_fail;
            return dp_cell;
        }

        dp_cell += (float)vl;
        i += (int)vl;
    }
    return dp_cell;
}
