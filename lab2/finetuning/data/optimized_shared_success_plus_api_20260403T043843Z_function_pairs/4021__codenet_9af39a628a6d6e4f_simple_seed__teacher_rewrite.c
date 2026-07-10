/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4021
 * Dataset record id: teacher::codenet_9af39a628a6d6e4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_9af39a628a6d6e4f_simple_seed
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
int simple_seed(int h, int w, const int *osenbei, int *temp, void (*calc)(int *)) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            temp[i * w + j] = osenbei[i * w + j];
        }
    }
    calc(temp);
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int h, int w, const int *osenbei, int *temp, void (*calc)(int *))
{
    if (h > 0 && w > 0) {
        size_t total = (size_t)h * (size_t)w;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - i);
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)osenbei + i, vl);
            __riscv_vse32_v_i32m8((int32_t *)temp + i, v, vl);
            i += vl;
        }
    }
    calc(temp);
    return 1;
}
