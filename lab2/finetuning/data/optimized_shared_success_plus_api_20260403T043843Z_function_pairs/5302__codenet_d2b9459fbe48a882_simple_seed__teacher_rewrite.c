/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5302
 * Dataset record id: teacher::codenet_d2b9459fbe48a882_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2b9459fbe48a882_simple_seed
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
void update_column_until_stable(int rows, int cols, int d[restrict static rows][cols], int i, int j) {
    int update = 1;
    while (update && d[i][j] == 0) {
        update = 0;
        for (int k = i - 1; k >= 0; --k) {
            int v = d[k][j];
            d[k + 1][j] = v;
            update |= (v > 0);
        }
        d[0][j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_column_until_stable(int rows, int cols, int d[restrict static rows][cols], int i, int j)
{
    int update = 1;
    const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    while (update && d[i][j] == 0) {
        update = 0;

        int k = i - 1;
        while (k >= 0) {
            size_t avl = (size_t)(k + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            int vl_i = (int)vl;
            int start = k + 1 - vl_i;

            const int32_t *src = (const int32_t *)&d[start][j];
            int32_t *dst = (int32_t *)&d[start + 1][j];

            vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            update |= (__riscv_vfirst_m_b32(mpos, vl) >= 0);

            __riscv_vsse32_v_i32m1(dst, stride, v, vl);
            k = start - 1;
        }

        d[0][j] = 0;
    }
}
