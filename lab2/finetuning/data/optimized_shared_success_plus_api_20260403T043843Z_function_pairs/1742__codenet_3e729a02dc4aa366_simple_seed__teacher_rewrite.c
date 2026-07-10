/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1742
 * Dataset record id: teacher::codenet_3e729a02dc4aa366_simple_seed::grounded_direct_v1
 * sample_id: codenet_3e729a02dc4aa366_simple_seed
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
void simple_seed(int hh, int ww, int h, int w, const int map[restrict h][w], void (*riku)(int, int)) {
    for (int k = 0; k < 9; ++k) {
        int lop = k / 3 - 1;
        int lop2 = k % 3 - 1;
        int nh = hh + lop;
        int nw = ww + lop2;
        int in_bounds = (nh >= 0 && nh < h && nw >= 0 && nw < w);
        if (in_bounds && map[nh][nw] == 1) {
            riku(nh, nw);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int hh, int ww, int h, int w, const int map[restrict h][w], void (*riku)(int, int))
{
    if (h <= 0 || w <= 0) return;

    for (int dh = -1; dh <= 1; ++dh) {
        int nh = hh + dh;
        if (nh < 0 || nh >= h) continue;

        int left = ww - 1;
        int right = ww + 1;

        int col_start = left < 0 ? 0 : left;
        int col_end = right >= w ? (w - 1) : right;
        if (col_start > col_end) continue;

        int count = col_end - col_start + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);

        const int32_t *base = (const int32_t *)&map[nh][col_start];
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        for (;;) {
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first < 0) {
                break;
            }

            riku(nh, col_start + (int)first);

            vbool32_t mpos = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)first, vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmnot_m_b32(mpos, vl), vl);
        }
    }
}
