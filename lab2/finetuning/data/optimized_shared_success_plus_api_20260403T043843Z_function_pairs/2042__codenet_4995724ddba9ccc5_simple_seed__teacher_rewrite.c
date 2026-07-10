/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2042
 * Dataset record id: teacher::codenet_4995724ddba9ccc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4995724ddba9ccc5_simple_seed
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
void ResetGrid(int h, int w, int *mas, int *cnt) {
    int total = h * w;
    for (int i = 0; i < total; i++) {
        *(mas + i) = 0;
    }
    *cnt = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ResetGrid(int h, int w, int *mas, int *cnt)
{
    int total = h * w;
    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(mas + i), vz, vl);
            i += (int)vl;
        }
    }
    *cnt = 0;
}
