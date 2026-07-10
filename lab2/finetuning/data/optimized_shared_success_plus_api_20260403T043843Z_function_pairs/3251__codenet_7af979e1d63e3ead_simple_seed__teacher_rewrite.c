/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3251
 * Dataset record id: teacher::codenet_7af979e1d63e3ead_simple_seed::grounded_direct_v1
 * sample_id: codenet_7af979e1d63e3ead_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void clear(int h, int flag[restrict][5]) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < 5; ++j) {
            flag[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear(int h, int flag[restrict][5])
{
    if (h <= 0) return;

    int32_t *p = (int32_t *)(void *)flag;
    size_t n = (size_t)h * (size_t)5;
    size_t idx = 0;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - idx);
        vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(p + idx, z, vl);
        idx += vl;
    }
}
