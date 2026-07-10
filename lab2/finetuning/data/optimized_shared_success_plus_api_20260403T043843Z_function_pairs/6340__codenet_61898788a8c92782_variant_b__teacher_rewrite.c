/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6340
 * Dataset record id: teacher::codenet_61898788a8c92782_variant_b::skeleton_first_v1
 * sample_id: codenet_61898788a8c92782_variant_b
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
void prune_matrix_by_neighbor_and_stride(const int *matrix, int rows, int cols, int neighbor_threshold, int *keep) {
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += matrix[rr_base + cc];
                }
            }
            keep[row_base + c] = (sum >= neighbor_threshold) ? 1 : 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int step = 2; step * step < cols; ++step) {
            if (keep[row_base + step]) {
                for (int c = step * 2; c < cols; c += step) {
                    if (matrix[row_base + c] <= matrix[row_base + step]) {
                        keep[row_base + c] = 0;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prune_matrix_by_neighbor_and_stride(const int *matrix, int rows, int cols, int neighbor_threshold, int *keep)
{
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int rr_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += matrix[rr_base + cc];
                    }
                }
                keep[row_base + c] = (sum >= neighbor_threshold) ? 1 : 0;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += matrix[rr_base + cc];
                }
            }
            keep[row_base + c] = (sum >= neighbor_threshold) ? 1 : 0;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *up = matrix + (r - 1) * cols + c;
            const int *md = matrix + r * cols + c;
            const int *dn = matrix + (r + 1) * cols + c;

            vint32m1_t up_l = __riscv_vle32_v_i32m1(up - 1, vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(up, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(up + 1, vl);

            vint32m1_t md_l = __riscv_vle32_v_i32m1(md - 1, vl);
            vint32m1_t md_m = __riscv_vle32_v_i32m1(md, vl);
            vint32m1_t md_r = __riscv_vle32_v_i32m1(md + 1, vl);

            vint32m1_t dn_l = __riscv_vle32_v_i32m1(dn - 1, vl);
            vint32m1_t dn_m = __riscv_vle32_v_i32m1(dn, vl);
            vint32m1_t dn_r = __riscv_vle32_v_i32m1(dn + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);

            vint32m1_t out;
            if (neighbor_threshold == INT32_MIN) {
                out = __riscv_vmv_v_x_i32m1(1, vl);
            } else {
                vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(sum, neighbor_threshold - 1, vl);
                vint32m1_t zero_vec = __riscv_vmv_v_x_i32m1(0, vl);
                out = __riscv_vmerge_vxm_i32m1(zero_vec, 1, ge_mask, vl);
            }

            __riscv_vse32_v_i32m1(keep + row_base + c, out, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += matrix[rr_base + cc];
                }
            }
            keep[row_base + c_last] = (sum >= neighbor_threshold) ? 1 : 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int step = 2; step * step < cols; ++step) {
            if (keep[row_base + step]) {
                const int step_val = matrix[row_base + step];
                int c0 = step + step;
                if (c0 < cols) {
                    int n = (cols - 1 - c0) / step + 1;
                    const int *matp = matrix + row_base + c0;
                    int *keepp = keep + row_base + c0;
                    const long stride_bytes = (long)step * (long)sizeof(int);
                    const vint32m1_t vstep = __riscv_vmv_v_x_i32m1(step_val, 1);
                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);

                    while (n > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                        vint32m1_t vmat = __riscv_vlse32_v_i32m1(matp, stride_bytes, vl);
                        vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vmat, step_val, vl);
                        __riscv_vsse32_v_i32m1_m(m, keepp, stride_bytes, __riscv_vmv_v_x_i32m1(0, vl), vl);
                        matp += (ptrdiff_t)vl * step;
                        keepp += (ptrdiff_t)vl * step;
                        n -= (int)vl;
                    }
                }
            }
        }
    }
}
