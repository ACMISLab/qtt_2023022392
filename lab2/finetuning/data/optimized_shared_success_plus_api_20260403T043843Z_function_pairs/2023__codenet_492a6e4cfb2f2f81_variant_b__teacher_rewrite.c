/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2023
 * Dataset record id: teacher::codenet_492a6e4cfb2f2f81_variant_b::grounded_direct_v1
 * sample_id: codenet_492a6e4cfb2f2f81_variant_b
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
int blur_and_count_hotspots(int rows, int cols, const int input[rows][cols], int output[rows][cols], int threshold)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int hotspots = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cells = 0;

            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    sum += input[rr][cc];
                    ++cells;
                }
            }

            output[r][c] = sum / cells;
            if (output[r][c] >= threshold) {
                ++hotspots;
            }
        }
    }

    return hotspots;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blur_and_count_hotspots(int rows,
                            int cols,
                            const int input[rows][cols],
                            int output[rows][cols],
                            int threshold)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int hotspots = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vcnt_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cells = 0;
                int r_begin = (r > 0) ? (r - 1) : r;
                int r_end = (r + 1 < rows) ? (r + 1) : r;
                int c_begin = (c > 0) ? (c - 1) : c;
                int c_end = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r_begin; rr <= r_end; ++rr) {
                    for (int cc = c_begin; cc <= c_end; ++cc) {
                        sum += input[rr][cc];
                        ++cells;
                    }
                }

                output[r][c] = sum / cells;
                if (output[r][c] >= threshold) {
                    ++hotspots;
                }
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int cells = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = 0; cc <= 1; ++cc) {
                    sum += input[rr][cc];
                    ++cells;
                }
            }
            output[r][c] = sum / cells;
            if (output[r][c] >= threshold) {
                ++hotspots;
            }
        }

        const int *row_prev = input[r - 1];
        const int *row_cur = input[r];
        const int *row_next = input[r + 1];
        int *out_row = output[r];

        for (int c = 1; c <= cols - 2; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t p0 = __riscv_vle32_v_i32m1(&row_prev[c - 1], vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1(&row_prev[c], vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1(&row_prev[c + 1], vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(&row_cur[c - 1], vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(&row_cur[c], vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(&row_cur[c + 1], vl);

            vint32m1_t n0 = __riscv_vle32_v_i32m1(&row_next[c - 1], vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1(&row_next[c], vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1(&row_next[c + 1], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            __riscv_vse32_v_i32m1(&out_row[c], avg, vl);

            vbool32_t m_hot = __riscv_vmsge_vx_i32m1_b32(avg, threshold, vl);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vadd = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_hot, vl);
            vcnt_acc = __riscv_vadd_vv_u32m1(vcnt_acc, vadd, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int sum = 0;
            int cells = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                    sum += input[rr][cc];
                    ++cells;
                }
            }
            output[r][c] = sum / cells;
            if (output[r][c] >= threshold) {
                ++hotspots;
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt_acc, vzero, vlmax);
    hotspots += (int)__riscv_vmv_x_s_u32m1_u32(vsum);

    return hotspots;
}
