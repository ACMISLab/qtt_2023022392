/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6041
 * Dataset record id: teacher::codenet_3bd79fc0b84e0916_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3bd79fc0b84e0916_simple_seed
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
int find_cheese_step(const char *maze, int h, int w, int sx, int sy, int cheese) {
    if (h <= 0 || w <= 0 || sx < 0 || sx >= h || sy < 0 || sy >= w) {
        return 0;
    }

    int idx = sx * w + sy;
    int end = h * w;
    int step = 0;
    char target = (char)('0' + cheese);

    while (idx < end) {
        if (maze[idx] == target) {
            return step;
        }
        ++idx;
        ++step;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_cheese_step(const char *maze, int h, int w, int sx, int sy, int cheese)
{
    if (h <= 0 || w <= 0 || sx < 0 || sx >= h || sy < 0 || sy >= w) {
        return 0;
    }

    int idx = sx * w + sy;
    int end = h * w;
    int step = 0;
    const uint8_t target = (uint8_t)('0' + cheese);

    const uint8_t *p = (const uint8_t *)maze + idx;
    int remaining = end - idx;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
        vbool8_t match = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        long pos = __riscv_vfirst_m_b8(match, vl);
        if (pos >= 0) {
            return step + (int)pos;
        }

        p += vl;
        remaining -= (int)vl;
        step += (int)vl;
    }

    return step;
}
