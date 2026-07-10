/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4969
 * Dataset record id: teacher::codenet_c2aac928f5b706e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_c2aac928f5b706e3_simple_seed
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
void board_to_buffer(const int *restrict b, int h, int *restrict out) {
    for (int i = 0; i < h * 5; ++i) {
        out[i] = b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void board_to_buffer(const int *restrict b, int h, int *restrict out)
{
    int n = h * 5;
    if (n <= 0) {
        return;
    }

    const int32_t *src = (const int32_t *)b;
    int32_t *dst = (int32_t *)out;
    size_t remaining = (size_t)n;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vb = __riscv_vle32_v_i32m1(src, vl);
        __riscv_vse32_v_i32m1(dst, vb, vl);
        src += vl;
        dst += vl;
        remaining -= vl;
    }
}
