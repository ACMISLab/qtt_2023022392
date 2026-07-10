/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4586
 * Dataset record id: teacher::codenet_b16945762896f902_simple_seed::grounded_direct_v1
 * sample_id: codenet_b16945762896f902_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void read_range(int *input, const int *src, int begin, int end) {
    for (int i = begin; i <= end; i++) {
        input[i] = src[i - begin];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void read_range(int *input, const int *src, int begin, int end)
{
    if (begin > end) {
        return;
    }

    int n = end - begin + 1;
    int32_t *dst = (int32_t *)(input + begin);
    const int32_t *s = (const int32_t *)src;

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t v = __riscv_vle32_v_i32m1(s, vl);
        __riscv_vse32_v_i32m1(dst, v, vl);
        dst += (int)vl;
        s += (int)vl;
        n -= (int)vl;
    }
}
