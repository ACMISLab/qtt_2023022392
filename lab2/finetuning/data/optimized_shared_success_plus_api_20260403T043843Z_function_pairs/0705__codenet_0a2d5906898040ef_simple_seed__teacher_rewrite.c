/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0705
 * Dataset record id: teacher::codenet_0a2d5906898040ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a2d5906898040ef_simple_seed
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
int simple_seed(int H, int W, const char map[H][W]) {
    int ci = -1, cj = -1;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            if (map[i][j] == '@') {
                ci = i;
                cj = j;
            }
        }
    }
    if (ci < 0) {
        return 0;
    }
    return ci * W + cj + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int H, int W, const char map[H][W])
{
    if (H <= 0 || W <= 0) return 0;

    const size_t width = (size_t)W;
    for (int i = H - 1; i >= 0; --i) {
        const uint8_t *row = (const uint8_t *)map[i];

        for (size_t j = width; j > 0; ) {
            const size_t vl = __riscv_vsetvl_e8m1(j);
            j -= vl;

            const uint8_t *base = row + (j + vl - 1);
            const vuint8m1_t v = __riscv_vlse8_v_u8m1(base, -(ptrdiff_t)1, vl);
            const vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
            const long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                const int found_j = (int)((j + vl - 1) - (size_t)idx);
                return i * W + found_j + 1;
            }
        }
    }
    return 0;
}
