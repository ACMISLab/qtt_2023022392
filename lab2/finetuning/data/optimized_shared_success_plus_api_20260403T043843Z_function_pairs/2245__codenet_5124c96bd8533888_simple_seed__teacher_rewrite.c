/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2245
 * Dataset record id: teacher::codenet_5124c96bd8533888_simple_seed::grounded_direct_v1
 * sample_id: codenet_5124c96bd8533888_simple_seed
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
void print_board(const int *restrict b, int h, int *restrict out) {
    int n = h * 5;
    for (int i = 0; i < n; ++i) {
        out[i] = b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void print_board(const int *restrict b, int h, int *restrict out)
{
    int n = h * 5;
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vb = __riscv_vle32_v_i32m8((const int32_t *)(b + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(out + i), vb, vl);
        i += (int)vl;
    }
}
