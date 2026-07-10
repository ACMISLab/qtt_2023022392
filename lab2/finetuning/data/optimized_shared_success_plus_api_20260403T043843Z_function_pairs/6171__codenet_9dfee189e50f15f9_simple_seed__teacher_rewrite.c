/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6171
 * Dataset record id: teacher::codenet_9dfee189e50f15f9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9dfee189e50f15f9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void build_rev_norm_norm(const float *buf, float *Rev_norm_norm, int length) {
    for (int i = 0; i < length; ++i) {
        Rev_norm_norm[i] = buf[length - 1 - i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_rev_norm_norm(const float *buf, float *Rev_norm_norm, int length)
{
    if (length <= 0) return;

    const float *src = buf + (size_t)length - 1;
    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vfloat32m1_t v =
            __riscv_vlse32_v_f32m1(src - i, -(long)sizeof(float), vl);
        __riscv_vse32_v_f32m1(Rev_norm_norm + i, v, vl);
        i += (int)vl;
    }
}
