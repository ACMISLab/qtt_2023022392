/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1060
 * Dataset record id: teacher::codenet_25938bec33599899_simple_seed::grounded_direct_v1
 * sample_id: codenet_25938bec33599899_simple_seed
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
void bfs(int *d, int h, int w, int sx, int sy) {
    int idx;
    int total;
    if (h <= 0 || w <= 0) {
        return;
    }
    total = h * w;
    for (idx = 0; idx < total; ++idx) {
        int r = idx / w;
        int c = idx - r * w;
        int dr = r - sx;
        int dc = c - sy;
        d[idx] = dr * dr + dc * dc;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs(int *d, int h, int w, int sx, int sy)
{
    if (h <= 0 || w <= 0) {
        return;
    }

    for (int r = 0; r < h; ++r) {
        int dr = r - sx;
        int dr2 = dr * dr;
        int *out_row = d + (size_t)r * (size_t)w;

        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            int base = c - sy;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vdc = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), base, vl);
            vint32m1_t vdc2 = __riscv_vmul_vv_i32m1(vdc, vdc, vl);
            vint32m1_t vout = __riscv_vadd_vx_i32m1(vdc2, (int32_t)dr2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + (size_t)c), vout, vl);
            c += (int)vl;
        }
    }
}
