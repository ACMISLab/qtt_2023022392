/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6947
 * Dataset record id: teacher::codenet_8a147794062a4006_variant_a::grounded_direct_v1
 * sample_id: codenet_8a147794062a4006_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int choose_column_by_left_pressure(const int *board, int rows, int cols, int row, int *best_col, int *pressure_sum)
{
    if (board == 0 || best_col == 0 || pressure_sum == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || row < 0 || row >= rows) {
        return -1;
    }

    int selected_col = -1;
    int selected_pressure = 0;
    int sum_pressure = 0;

    for (int c = 0; c < cols; ++c) {
        int pressure = 0;

        for (int i = 0; i < c; ++i) {
            pressure += (board[row * cols + i] != 0);
        }

        int r = row - 1;
        int j = c - 1;
        int dist = 1;
        while (r >= 0 && j >= 0) {
            int v = board[r * cols + j];
            if (v != 0) {
                pressure += (dist <= 2) ? 2 : 1;
            }
            --r;
            --j;
            ++dist;
        }

        r = row + 1;
        j = c - 1;
        dist = 1;
        while (r < rows && j >= 0) {
            int v = board[r * cols + j];
            if (v != 0) {
                pressure += (dist <= 2) ? 2 : 1;
            }
            ++r;
            --j;
            ++dist;
        }

        sum_pressure += pressure;
        if (selected_col < 0 || pressure < selected_pressure || (pressure == selected_pressure && c < selected_col)) {
            selected_col = c;
            selected_pressure = pressure;
        }
    }

    *best_col = selected_col;
    *pressure_sum = sum_pressure;
    return selected_pressure;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_column_by_left_pressure(const int *board, int rows, int cols, int row, int *best_col, int *pressure_sum)
{
    if (board == 0 || best_col == 0 || pressure_sum == 0) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || row < 0 || row >= rows) {
        return -1;
    }

    const int32_t *row_base = (const int32_t *)(board + row * cols);
    int pressure_vla[cols > 0 ? cols : 1];

    int run = 0;
    for (int c = 0; c < cols; ++c) {
        pressure_vla[c] = run;
        run += (row_base[c] != 0);
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    int max_du = row;
    if (max_du > cols - 1) max_du = cols - 1;
    for (int d = 1; d <= max_du; ++d) {
        const int weight = (d <= 2) ? 2 : 1;
        const int32_t *src_row = (const int32_t *)(board + (row - d) * cols);
        int target = d;
        int len = cols - d;
        int off = 0;
        while (off < len) {
            const int rem = len - off;
            const size_t vl = (rem >= (int)vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)rem);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_row + off, vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pressure_vla + target + off), vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
            vint32m1_t vp_plus = __riscv_vadd_vx_i32m1(vp, weight, vl);
            vp = __riscv_vmerge_vvm_i32m1(vp, vp_plus, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(pressure_vla + target + off), vp, vl);
            off += (int)vl;
        }
    }

    int max_dd = rows - 1 - row;
    if (max_dd > cols - 1) max_dd = cols - 1;
    for (int d = 1; d <= max_dd; ++d) {
        const int weight = (d <= 2) ? 2 : 1;
        const int32_t *src_row = (const int32_t *)(board + (row + d) * cols);
        int target = d;
        int len = cols - d;
        int off = 0;
        while (off < len) {
            const int rem = len - off;
            const size_t vl = (rem >= (int)vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)rem);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_row + off, vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pressure_vla + target + off), vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
            vint32m1_t vp_plus = __riscv_vadd_vx_i32m1(vp, weight, vl);
            vp = __riscv_vmerge_vvm_i32m1(vp, vp_plus, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(pressure_vla + target + off), vp, vl);
            off += (int)vl;
        }
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(INT_MAX, vlmax);
    vuint32m1_t vmin_idx = __riscv_vmv_v_x_u32m1(UINT32_MAX, vlmax);

    for (int base = 0; base < cols; base += (int)vlmax) {
        const int rem = cols - base;
        const size_t vl = (rem >= (int)vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)rem);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pressure_vla + base), vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);

        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v, vmin, vl);
        vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(v, vmin, vl);
        vbool32_t m_idx_lt = __riscv_vmsltu_vv_u32m1_b32(idx, vmin_idx, vl);
        vbool32_t m_tie = __riscv_vmand_mm_b32(m_eq, m_idx_lt, vl);
        vbool32_t m_upd = __riscv_vmor_mm_b32(m_lt, m_tie, vl);

        vmin = __riscv_vmerge_vvm_i32m1_tu(vmin, vmin, v, m_upd, vl);
        vmin_idx = __riscv_vmerge_vvm_u32m1_tu(vmin_idx, vmin_idx, idx, m_upd, vl);
    }

    int sum_pressure = 0;
    {
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vz, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&sum_pressure, vred, 1);
    }

    int min_pressure = 0;
    {
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INT_MAX, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinf, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&min_pressure, vred, 1);
    }

    uint32_t selected_col_u = 0;
    {
        vint32m1_t vmin_scalar = __riscv_vmv_v_x_i32m1(min_pressure, vlmax);
        vbool32_t m = __riscv_vmseq_vv_i32m1_b32(vmin, vmin_scalar, vlmax);
        vuint32m1_t vinf = __riscv_vmv_v_x_u32m1(UINT32_MAX, vlmax);
        vuint32m1_t idx_sel = __riscv_vmerge_vvm_u32m1(vinf, vmin_idx, m, vlmax);
        vuint32m1_t vred = __riscv_vredminu_vs_u32m1_u32m1(idx_sel, vinf, vlmax);
        __riscv_vse32_v_u32m1((uint32_t *)&selected_col_u, vred, 1);
    }

    *best_col = (int)selected_col_u;
    *pressure_sum = sum_pressure;
    return min_pressure;
}
