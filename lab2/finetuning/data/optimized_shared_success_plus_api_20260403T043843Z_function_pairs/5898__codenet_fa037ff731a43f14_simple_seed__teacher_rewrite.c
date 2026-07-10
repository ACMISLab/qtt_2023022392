/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5898
 * Dataset record id: teacher::codenet_fa037ff731a43f14_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa037ff731a43f14_simple_seed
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
void load_grid(char *g, const char *src, int h, int w) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            g[i * w + j] = src[i * (w + 1) + j + 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void load_grid(char *g, const char *src, int h, int w)
{
    if (h <= 0 || w <= 0) return;

    for (int i = 0; i < h; ++i) {
        const uint8_t *sp = (const uint8_t *)src + (size_t)i * (size_t)(w + 1) + 1;
        uint8_t *gd = (uint8_t *)g + (size_t)i * (size_t)w;

        int remaining = w;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(sp, vl);
            __riscv_vse8_v_u8m8(gd, v, vl);
            sp += vl;
            gd += vl;
            remaining -= (int)vl;
        }
    }
}
