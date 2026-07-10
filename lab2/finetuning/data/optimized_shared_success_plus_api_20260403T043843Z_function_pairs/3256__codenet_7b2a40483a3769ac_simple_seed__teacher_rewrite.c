/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3256
 * Dataset record id: teacher::codenet_7b2a40483a3769ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b2a40483a3769ac_simple_seed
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
int calc(int h, int w, int inf, int *d, int start_idx) {
    int size = (h + 2) * (w + 2);
    for (int i = 0; i < size; i++) d[i] = inf;
    if (start_idx >= 0 && start_idx < size) d[start_idx] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int h, int w, int inf, int *d, int start_idx)
{
    int size = (h + 2) * (w + 2);

    int i = 0;
    while (i < size) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(size - i));
        vint32m8_t vinf = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), vinf, vl);
        i += (int)vl;
    }

    if (start_idx >= 0 && start_idx < size) d[start_idx] = 0;
    return 0;
}
