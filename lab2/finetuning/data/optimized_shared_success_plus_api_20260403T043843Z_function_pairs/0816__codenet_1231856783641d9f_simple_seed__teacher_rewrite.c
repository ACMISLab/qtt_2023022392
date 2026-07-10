/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0816
 * Dataset record id: teacher::codenet_1231856783641d9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_1231856783641d9f_simple_seed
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
void fill_seed_simple(int max, int x, int y, int c, const int map[max][max], int color[max][max]) {
    color[x][y] = c;
    for (int i = 0; i < 9; ++i) {
        int nx = x + i / 3 - 1;
        int ny = y + i % 3 - 1;
        if (i != 4 && nx >= 0 && nx < max && ny >= 0 && ny < max && map[nx][ny] == 1 && color[nx][ny] == 0) {
            color[nx][ny] = c;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_seed_simple(int max, int x, int y, int c, const int map[max][max], int color[max][max])
{
    color[x][y] = c;

    const int32_t c32 = (int32_t)c;

    for (int dx = -1; dx <= 1; ++dx) {
        int nx = x + dx;
        if (nx < 0 || nx >= max) continue;

        int col_start = y - 1;
        if (col_start < 0) col_start = 0;
        int col_end = y + 1;
        if (col_end >= max) col_end = max - 1;
        int len = col_end - col_start + 1;
        if (len <= 0) continue;

        const int32_t *map_ptr = (const int32_t *)&map[nx][col_start];
        int32_t *col_ptr = (int32_t *)&color[nx][col_start];

        int remaining = len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t mv = __riscv_vle32_v_i32m1(map_ptr, vl);
            vint32m1_t cv = __riscv_vle32_v_i32m1(col_ptr, vl);

            vbool32_t m_map = __riscv_vmseq_vx_i32m1_b32(mv, 1, vl);
            vbool32_t m_col = __riscv_vmseq_vx_i32m1_b32(cv, 0, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_map, m_col, vl);

            vint32m1_t vc = __riscv_vmv_v_x_i32m1(c32, vl);
            __riscv_vse32_v_i32m1_m(m, col_ptr, vc, vl);

            map_ptr += vl;
            col_ptr += vl;
            remaining -= (int)vl;
        }
    }
}
