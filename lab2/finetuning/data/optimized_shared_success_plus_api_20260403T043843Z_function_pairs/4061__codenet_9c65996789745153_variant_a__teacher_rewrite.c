/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4061
 * Dataset record id: teacher::codenet_9c65996789745153_variant_a::grounded_direct_v1
 * sample_id: codenet_9c65996789745153_variant_a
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
int flood_clear_even_rows(char *grid, int rows, int cols, int start_r, int start_c, char target, int *queue, int *row_counts) {
    if (grid == 0 || queue == 0 || row_counts == 0 || rows <= 0 || cols <= 0) return 0;
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) return 0;
    if (target == '.') return 0;

    for (int r = 0; r < rows; ++r) row_counts[r] = 0;

    int start = start_r * cols + start_c;
    if (grid[start] != target) return 0;

    int tail = 0;
    queue[tail++] = start;
    grid[start] = '.';

    for (int head = 0; head < tail; ++head) {
        int idx = queue[head];
        int r = idx / cols;
        int c = idx - r * cols;

        row_counts[r] += 1;

        if (c > 0) {
            int n = idx - 1;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (c + 1 < cols) {
            int n = idx + 1;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (r > 0) {
            int n = idx - cols;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (r + 1 < rows) {
            int n = idx + cols;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
    }

    int even_row_reduction = 0;
    for (int r = 0; r < rows; r += 2) {
        even_row_reduction += row_counts[r];
    }

    return even_row_reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flood_clear_even_rows(char *grid, int rows, int cols, int start_r, int start_c, char target, int *queue, int *row_counts)
{
    if (grid == 0 || queue == 0 || row_counts == 0 || rows <= 0 || cols <= 0) return 0;
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) return 0;
    if (target == '.') return 0;

    int r_init = 0;
    while (r_init < rows) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r_init));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row_counts + r_init), vz, vl);
        r_init += (int)vl;
    }

    int start = start_r * cols + start_c;
    if (grid[start] != target) return 0;

    int tail = 0;
    queue[tail++] = start;
    grid[start] = '.';

    for (int head = 0; head < tail; ++head) {
        int idx = queue[head];
        int r = idx / cols;
        int c = idx - r * cols;

        row_counts[r] += 1;

        if (c > 0) {
            int n = idx - 1;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (c + 1 < cols) {
            int n = idx + 1;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (r > 0) {
            int n = idx - cols;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
        if (r + 1 < rows) {
            int n = idx + cols;
            if (grid[n] == target) {
                grid[n] = '.';
                queue[tail++] = n;
            }
        }
    }

    int even_row_reduction = 0;
    int even_count = (rows + 1) >> 1;
    if (even_count > 0) {
        ptrdiff_t stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)even_count);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        int i = 0;
        for (; i + (int)vlmax <= even_count; i += (int)vlmax) {
            vint32m1_t v =
                __riscv_vlse32_v_i32m1((const int32_t *)(row_counts + (ptrdiff_t)(2 * i)), stride_bytes, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        if (i < even_count) {
            size_t rem = (size_t)(even_count - i);
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            vint32m1_t v =
                __riscv_vlse32_v_i32m1_m(m_valid, (const int32_t *)(row_counts + (ptrdiff_t)(2 * i)), stride_bytes, vlmax);
            v = __riscv_vmerge_vvm_i32m1(v, vzero, m_valid, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t lane0[1];
        __riscv_vse32_v_i32m1(lane0, red, 1);
        even_row_reduction = (int)lane0[0];
    }

    return even_row_reduction;
}
