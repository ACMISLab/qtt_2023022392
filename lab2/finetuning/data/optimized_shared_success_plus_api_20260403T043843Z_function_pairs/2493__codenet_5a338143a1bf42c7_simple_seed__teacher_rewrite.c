/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2493
 * Dataset record id: teacher::codenet_5a338143a1bf42c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_5a338143a1bf42c7_simple_seed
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
void collapse_marked_cells(int rows, int cols, int temp, int d[restrict rows][cols]) {
    for (int j = 0; j < cols; ++j) {
        int counter = 0;
        for (int i = rows - 1; i > temp; --i) {
            if (d[i][j] == -1) counter++;
            else d[i + counter][j] = d[i][j];
        }
        for (int i = 0; i < counter; ++i) d[temp + 1 + i][j] = -10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_marked_cells(int rows, int cols, int temp, int d[restrict rows][cols])
{
    int counters[cols];
    for (int j = 0; j < cols; ++j) counters[j] = 0;

    for (int i = rows - 1; i > temp; --i) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            const int32_t *row_ptr = (const int32_t *)&d[i][j];
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)&counters[j], vl);

            vbool32_t m_is_neg1 = __riscv_vmseq_vx_i32m1_b32(v, -1, vl);
            vbool32_t m_store = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);

            vuint32m1_t vdest_row =
                __riscv_vadd_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vcnt), (uint32_t)i, vl);
            vuint32m1_t vrow_off = __riscv_vmul_vx_u32m1(vdest_row, (uint32_t)cols, vl);
            vuint32m1_t velem = __riscv_vadd_vv_u32m1(vrow_off, vcol, vl);
            vuint32m1_t vbyte_off = __riscv_vmul_vx_u32m1(velem, 4u, vl);

            __riscv_vsuxei32_v_i32m1_m(m_store, (int32_t *)&d[0][0], vbyte_off, v, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_is_neg1, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
            __riscv_vse32_v_i32m1((int32_t *)&counters[j], vcnt, vl);

            j += (int)vl;
        }
    }

    for (int j = 0; j < cols; ++j) {
        int counter = counters[j];
        for (int k = 0; k < counter; ++k) {
            d[temp + 1 + k][j] = -10;
        }
    }
}
