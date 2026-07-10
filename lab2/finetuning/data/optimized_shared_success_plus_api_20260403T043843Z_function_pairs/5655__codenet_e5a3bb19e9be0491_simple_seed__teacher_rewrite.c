/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5655
 * Dataset record id: teacher::codenet_e5a3bb19e9be0491_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5a3bb19e9be0491_simple_seed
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
long long root(long long n, const float *restrict in, float *restrict out, int len) {
    long long ret = (long long)__builtin_sqrtl((long double)n);
    while (ret * ret > n) ret--;
    while ((ret + 1) * (ret + 1) <= n) ret++;

    float scale = (float)ret;
    int i = 0;
    while (i < len) {
        out[i] = in[i] * scale;
        i++;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long root(long long n, const float *restrict in, float *restrict out, int len)
{
    long long ret = (long long)__builtin_sqrtl((long double)n);
    while (ret * ret > n) ret--;
    while ((ret + 1) * (ret + 1) <= n) ret++;

    float scale = (float)ret;

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(in + i, vl);
        vfloat32m8_t vy = __riscv_vfmul_vf_f32m8(vx, scale, vl);
        __riscv_vse32_v_f32m8(out + i, vy, vl);
        i += (int)vl;
    }

    return ret;
}
