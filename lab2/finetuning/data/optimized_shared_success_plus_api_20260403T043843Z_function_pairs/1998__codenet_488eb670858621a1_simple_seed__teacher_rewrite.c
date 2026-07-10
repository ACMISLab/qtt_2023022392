/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1998
 * Dataset record id: teacher::codenet_488eb670858621a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_488eb670858621a1_simple_seed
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
int find_start_position(const char *map, int h, int w, int *sx, int *sy) {
    *sx = -1;
    *sy = -1;
    for (int idx = 0; idx < h * w; ++idx) {
        if (map[idx] == 'S') {
            *sx = idx / w;
            *sy = idx % w;
            break;
        }
    }
    return *sx != -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_start_position(const char *map, int h, int w, int *sx, int *sy)
{
    *sx = -1;
    *sy = -1;

    int total = h * w;
    if (total <= 0) {
        return 0;
    }

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(map + idx), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            int found = idx + (int)pos;
            *sx = found / w;
            *sy = found % w;
            return 1;
        }
        idx += (int)vl;
    }

    return 0;
}
