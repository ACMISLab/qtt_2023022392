/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5135
 * Dataset record id: teacher::codenet_cac44e82c0f5de20_simple_seed::grounded_direct_v1
 * sample_id: codenet_cac44e82c0f5de20_simple_seed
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
_Bool simple_seed(int num, int h, int w, const int *osenbei, int *temp, void (*calc)(int *, int, int)) {
    if (num == h) {
        return 1;
    }
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            temp[i * w + j] = osenbei[i * w + j];
        }
    }
    calc(temp, h, w);
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool simple_seed(int num, int h, int w, const int *osenbei, int *temp, void (*calc)(int *, int, int))
{
    if (num == h) {
        return 1;
    }

    if (h > 0 && w > 0) {
        size_t total = (size_t)h * (size_t)w;
        const int32_t *src = (const int32_t *)osenbei;
        int32_t *dst = (int32_t *)temp;
        size_t idx = 0;

        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - idx);
            vint32m8_t v = __riscv_vle32_v_i32m8(src + idx, vl);
            __riscv_vse32_v_i32m8(dst + idx, v, vl);
            idx += vl;
        }
    }

    calc(temp, h, w);
    return 0;
}
