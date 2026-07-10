/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2383
 * Dataset record id: teacher::codenet_567bf4457ee5b586_simple_seed::grounded_direct_v1
 * sample_id: codenet_567bf4457ee5b586_simple_seed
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
void mapDraw(int w, int h, const char *restrict map, char *restrict out) {
    for (int i = 0; i < h; ++i) {
        int in_row = i * w;
        int out_row = i * (w + 1);
        for (int j = 0; j < w; ++j) {
            out[out_row + j] = map[in_row + j];
        }
        out[out_row + w] = '\n';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mapDraw(int w, int h, const char *restrict map, char *restrict out)
{
    if (h <= 0) return;

    for (int i = 0; i < h; ++i) {
        int in_row = i * w;
        int out_row = i * (w + 1);

        const unsigned char *in = (const unsigned char *)(map + in_row);
        unsigned char *o = (unsigned char *)(out + out_row);

        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(w - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(in + j, vl);
            __riscv_vse8_v_u8m8(o + j, v, vl);
            j += (int)vl;
        }

        o[w] = '\n';
    }
}
