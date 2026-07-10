/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3270
 * Dataset record id: teacher::codenet_7bd0c463b03fa4c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bd0c463b03fa4c3_simple_seed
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
void apply_move_north(char d, int curx, int w, int mas[restrict static 21][21], int *restrict cury, int *restrict n) {
    if (d == 'N') {
        int y0 = *cury;
        if (y0 + w <= 20) {
            int removed = 0;
            for (int i = 1; i <= w; ++i) {
                int y = y0 + i;
                int hit = (mas[curx][y] == 1);
                mas[curx][y] = hit ? 0 : mas[curx][y];
                removed += hit;
            }
            *cury = y0 + w;
            *n -= removed;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_move_north(char d, int curx, int w, int mas[restrict static 21][21], int *restrict cury, int *restrict n)
{
    if (d != 'N') return;

    int y0 = *cury;
    if (y0 + w > 20) return;

    int removed = 0;
    int y = y0 + 1;
    int remaining = w;

    if (remaining > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        int vlmax_i = (int)vlmax;

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (; remaining >= vlmax_i; remaining -= vlmax_i, y += vlmax_i) {
            const int32_t *p = (const int32_t *)(const void *)&mas[curx][y];
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);

            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            vint32m1_t vhits = __riscv_vmerge_vxm_i32m1(vzero, 1, m1, vlmax);
            vcount = __riscv_vadd_vv_i32m1(vcount, vhits, vlmax);

            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(v, 0, m1, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(const void *)&mas[curx][y], vout, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        removed = (int)sum;
    }

    for (int i = 0; i < remaining; ++i) {
        int yy = y + i;
        int hit = (mas[curx][yy] == 1);
        if (hit) {
            mas[curx][yy] = 0;
        }
        removed += hit;
    }

    *cury = y0 + w;
    *n -= removed;
}
