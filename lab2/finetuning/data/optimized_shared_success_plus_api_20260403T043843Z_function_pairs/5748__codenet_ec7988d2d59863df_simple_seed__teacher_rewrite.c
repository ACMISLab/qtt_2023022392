/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5748
 * Dataset record id: teacher::codenet_ec7988d2d59863df_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec7988d2d59863df_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
int ncm(int n, int m, const float *restrict in, float *restrict out, int len) {
    double ans = 1.0;
    for (int i = 0; i < m; i++) {
        ans = ans * ((double)n - (double)i) / ((double)m - (double)i);
    }

    float scale = (float)ans;
    for (int i = 0; i < len; i++) {
        out[i] = in[i] * scale;
    }

    return (int)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ncm(int n, int m, const float *restrict in, float *restrict out, int len)
{
    double ans = 1.0;
    for (int i = 0; i < m; i++) {
        ans = ans * ((double)n - (double)i) / ((double)m - (double)i);
    }

    float scale = (float)ans;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + i, vl);
        vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
        __riscv_vse32_v_f32m8(out + i, vout, vl);
        i += (int)vl;
    }

    return (int)ans;
}
