/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2114
 * Dataset record id: teacher::codenet_4c65abb51dea9eae_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c65abb51dea9eae_simple_seed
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
int simple_seed(const int map[restrict static 400][400], int fg) {
    int x = fg;
    int new_fg = -1;
    const int *restrict flat = &map[0][0];

    for (int k = 0; k < 400 * 400; ++k) {
        int col = k % 400;
        int take = (flat[k] == 1) && ((new_fg == -1) || (col < new_fg));
        new_fg = take ? col : new_fg;
    }

    x -= new_fg;
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int map[restrict static 400][400], int fg)
{
    int new_fg = -1;

    for (int r = 0; r < 400 && new_fg != 0; ++r) {
        int limit = (new_fg < 0) ? 400 : new_fg;
        const int32_t *rowp = (const int32_t *)(map[r]);

        int col = 0;
        while (col < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - col));
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp + col, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                new_fg = col + (int)first;
                break;
            }
            col += (int)vl;
        }
    }

    return fg - new_fg;
}
