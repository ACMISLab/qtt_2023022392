/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0547
 * Dataset record id: teacher::codenet_126aa77c930c8e8f_variant_a::grounded_direct_v1
 * sample_id: codenet_126aa77c930c8e8f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int flood_fill_strided(char *grid, int rows, int cols, int row_stride,
                       int start_row, int start_col,
                       char target, char replacement,
                       int *queue) {
    if (!grid || !queue || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (target == replacement) {
        return 0;
    }

    int start_idx = start_row * row_stride + start_col;
    if (grid[start_idx] != target) {
        return 0;
    }

    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    int total_cells = rows * cols;
    int head = 0;
    int tail = 0;
    int changed = 0;

    queue[tail++] = start_row * cols + start_col;
    grid[start_idx] = replacement;

    while (head < tail) {
        int cell = queue[head++];
        int r = cell / cols;
        int c = cell - r * cols;
        changed += 1;

        for (int k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * row_stride + nc;
                if (grid[nidx] == target) {
                    grid[nidx] = replacement;
                    if (tail < total_cells) {
                        queue[tail++] = nr * cols + nc;
                    }
                }
            }
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flood_fill_strided(char *grid, int rows, int cols, int row_stride, int start_row, int start_col, char target, char replacement, int *queue)
{
    if (!grid || !queue || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (target == replacement) {
        return 0;
    }

    int start_idx = start_row * row_stride + start_col;
    if (grid[start_idx] != target) {
        return 0;
    }

    int total_cells = rows * cols;
    int head = 0;
    int tail = 0;
    int changed = 0;

    queue[tail++] = start_row * cols + start_col;
    grid[start_idx] = replacement;

    const int dr_arr[4] = { -1, 1, 0, 0 };
    const int dc_arr[4] = { 0, 0, -1, 1 };

    const size_t vl4 = __riscv_vsetvl_e32m1(4);

    const vint32m1_t vdr = __riscv_vle32_v_i32m1(dr_arr, vl4);
    const vint32m1_t vdc = __riscv_vle32_v_i32m1(dc_arr, vl4);
    const vint8mf4_t vrepl = __riscv_vmv_v_x_i8mf4((int8_t)replacement, vl4);

    while (head < tail) {
        int cell = queue[head++];
        int r = cell / cols;
        int c = cell - r * cols;
        changed += 1;

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl4);
        vint32m1_t vc = __riscv_vmv_v_x_i32m1(c, vl4);

        vint32m1_t vnr = __riscv_vadd_vv_i32m1(vr, vdr, vl4);
        vint32m1_t vnc = __riscv_vadd_vv_i32m1(vc, vdc, vl4);

        vbool32_t m_r_ge0 = __riscv_vmsge_vx_i32m1_b32(vnr, 0, vl4);
        vbool32_t m_r_lt = __riscv_vmslt_vx_i32m1_b32(vnr, rows, vl4);
        vbool32_t m_c_ge0 = __riscv_vmsge_vx_i32m1_b32(vnc, 0, vl4);
        vbool32_t m_c_lt = __riscv_vmslt_vx_i32m1_b32(vnc, cols, vl4);

        vbool32_t m_in = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_r_ge0, m_r_lt, vl4), __riscv_vmand_mm_b32(m_c_ge0, m_c_lt, vl4), vl4);

        vint32m1_t vrow = __riscv_vmul_vx_i32m1(vnr, row_stride, vl4);
        vint32m1_t vidx = __riscv_vadd_vv_i32m1(vrow, vnc, vl4);
        vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);

        vint8mf4_t vcur = __riscv_vluxei32_v_i8mf4_m(m_in, (const int8_t *)grid, vidx_u, vl4);
        vbool32_t m_eq = __riscv_vmseq_vx_i8mf4_b32(vcur, (int8_t)target, vl4);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_in, m_eq, vl4);

        __riscv_vsuxei32_v_i8mf4_m(m_hit, (int8_t *)grid, vidx_u, vrepl, vl4);

        unsigned long hit_cnt = __riscv_vcpop_m_b32(m_hit, vl4);
        if (hit_cnt != 0) {
            int space = total_cells - tail;
            if (space > 0) {
                if ((unsigned long)space < hit_cnt) {
                    hit_cnt = (unsigned long)space;
                }

                vint32m1_t vcol = __riscv_vmul_vx_i32m1(vnr, cols, vl4);
                vint32m1_t vcell_id = __riscv_vadd_vv_i32m1(vcol, vnc, vl4);

                vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vcell_id, m_hit, vl4);
                size_t vlt = __riscv_vsetvl_e32m1((size_t)hit_cnt);
                __riscv_vse32_v_i32m1(queue + tail, vpacked, vlt);
                tail += (int)hit_cnt;
            }
        }
    }

    return changed;
}
