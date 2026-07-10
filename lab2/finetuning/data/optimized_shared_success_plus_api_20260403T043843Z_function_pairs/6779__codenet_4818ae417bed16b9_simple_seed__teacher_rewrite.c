/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6779
 * Dataset record id: teacher::codenet_4818ae417bed16b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_4818ae417bed16b9_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int get_seed_distance(const char *map, const int *d, int w, int sx) {
    int sy = 0;
    int base = sx * w;
    for (int i = 0; i < w; ++i) {
        if (map[base + i] != 'X') {
            sy = i;
            break;
        }
    }
    return d[base + sy];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_seed_distance(const char *map, const int *d, int w, int sx)
{
    int base = sx * w;

    if (w <= 0) {
        return d[base];
    }

    const uint8_t *row = (const uint8_t *)(const void *)(map + base);
    const int *drow = d + base;

    int i = 0;
    while (i < w) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(w - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1(row + i, vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)'X', vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            return drow[i + (int)pos];
        }
        i += (int)vl;
    }

    return drow[0];
}
