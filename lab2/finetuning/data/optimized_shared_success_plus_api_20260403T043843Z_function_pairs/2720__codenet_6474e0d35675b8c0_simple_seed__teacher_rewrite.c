/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2720
 * Dataset record id: teacher::codenet_6474e0d35675b8c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_6474e0d35675b8c0_simple_seed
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
void copy(int h, const int (*restrict data)[5], int (*restrict cpdata)[5]) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < 5; ++j) {
            cpdata[i][j] = data[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy(int h, const int (*restrict data)[5], int (*restrict cpdata)[5])
{
    for (int i = 0; i < h; ++i) {
        const int32_t *src = (const int32_t *)&data[i][0];
        int32_t *dst = (int32_t *)&cpdata[i][0];

        size_t vl = __riscv_vsetvl_e32m2(5u);
        vint32m2_t v = __riscv_vle32_v_i32m2(src, vl);
        __riscv_vse32_v_i32m2(dst, v, vl);
    }
}
