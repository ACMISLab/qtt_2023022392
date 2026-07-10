/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4032
 * Dataset record id: teacher::codenet_9b3ac28c4be70961_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b3ac28c4be70961_simple_seed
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
_Bool codenet_simple_seed_fp_v1_simple_seed(int x, const float *restrict src, float *restrict dst, int n)
{
    int is_prime = (x >= 2);
    for (int i = 2; i <= x / i; ++i) {
        is_prime &= ((x % i) != 0);
    }

    float scale = is_prime ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i] * scale;
    }

    return (_Bool)is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool codenet_simple_seed_fp_v1_simple_seed(int x, const float *restrict src, float *restrict dst, int n)
{
    int is_prime = (x >= 2);
    for (int i = 2; is_prime && i <= x / i; ++i) {
        if ((x % i) == 0) {
            is_prime = 0;
            break;
        }
    }

    float scale = is_prime ? 1.0f : 0.0f;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + i, vl);
        vfloat32m1_t vdst = __riscv_vfmul_vf_f32m1(vsrc, scale, vl);
        __riscv_vse32_v_f32m1(dst + i, vdst, vl);
        i += (int)vl;
    }

    return (_Bool)is_prime;
}
