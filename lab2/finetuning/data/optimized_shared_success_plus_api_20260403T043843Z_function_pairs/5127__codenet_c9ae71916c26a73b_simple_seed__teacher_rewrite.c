/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5127
 * Dataset record id: teacher::codenet_c9ae71916c26a73b_simple_seed::grounded_direct_v1
 * sample_id: codenet_c9ae71916c26a73b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void copy_1based_linear(int r, int c, const int *a, int *b) {
    int width = c + 1;
    for (int k = 0; k < r * c; ++k) {
        int i = k / c + 1;
        int j = k % c + 1;
        b[i * width + j] = a[i * width + j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_1based_linear(int r, int c, const int *a, int *b)
{
    int width = c + 1;
    if (r <= 0 || c <= 0) return;

    for (int i = 1; i <= r; ++i) {
        int base = i * width + 1;
        const int *src = a + base;
        int *dst = b + base;

        int j = 0;
        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(c - j));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(src + j), vl);
            __riscv_vse32_v_i32m8((int32_t *)(dst + j), v, vl);
            j += (int)vl;
        }
    }
}
