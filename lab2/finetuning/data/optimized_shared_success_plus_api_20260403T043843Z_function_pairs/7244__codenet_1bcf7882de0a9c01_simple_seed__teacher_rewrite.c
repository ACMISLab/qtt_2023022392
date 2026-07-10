/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7244
 * Dataset record id: teacher::codenet_1bcf7882de0a9c01_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bcf7882de0a9c01_simple_seed
 * split: test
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
int find_digit_distance(const char *maps, int h, int w, int y, int x, int num) {
    int i = 0;
    int target = num + '0';
    int total;

    if (maps == 0 || h <= 0 || w <= 0) return -1;

    total = h * w;
    while (i < total) {
        if (maps[i] == target) {
            int ty = i / w;
            int tx = i - ty * w;
            int dy = ty - y;
            int dx = tx - x;
            if (dy < 0) dy = -dy;
            if (dx < 0) dx = -dx;
            return dy + dx;
        }
        ++i;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_digit_distance(const char *maps, int h, int w, int y, int x, int num)
{
    int target = num + '0';
    int total;

    if (maps == 0 || h <= 0 || w <= 0) return -1;

    total = h * w;
    if (total <= 0) return -1;

    size_t i = 0;
    const uint8_t target_u8 = (uint8_t)target;

    while (i < (size_t)total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)total - i);

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)maps + i, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target_u8, vl);

        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            int idx = (int)(i + (size_t)first);
            int ty = idx / w;
            int tx = idx - ty * w;
            int dy = ty - y;
            int dx = tx - x;
            if (dy < 0) dy = -dy;
            if (dx < 0) dx = -dx;
            return dy + dx;
        }

        i += vl;
    }

    return -1;
}
