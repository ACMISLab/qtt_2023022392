/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4795
 * Dataset record id: teacher::codenet_baf1a2e1be2950a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_baf1a2e1be2950a1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void toggle_row_binary(int *data, int row, int cols) {
    int base = row * cols;
    for (int i = 0; i < cols; ++i) {
        data[base + i] = 1 - data[base + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void toggle_row_binary(int *data, int row, int cols)
{
    int base = row * cols;
    int32_t *p = (int32_t *)data + base;

    for (int i = 0; i < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        v = __riscv_vrsub_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += (int)vl;
    }
}
