/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2052
 * Dataset record id: teacher::codenet_49b6f7a37693bab5_variant_b::grounded_direct_v1
 * sample_id: codenet_49b6f7a37693bab5_variant_b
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
int sieve_like_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int updated = 0;
    int limit = rows < cols ? rows : cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = 0;
        }
    }

    for (int step = 2; step * step <= limit; ++step) {
        int block_jump = step * 4;
        for (int rb = step * 2; rb < rows; rb += block_jump) {
            int r_stop = rb + block_jump;
            if (r_stop > rows) {
                r_stop = rows;
            }

            for (int cb = step * 2; cb < cols; cb += block_jump) {
                int c_stop = cb + block_jump;
                if (c_stop > cols) {
                    c_stop = cols;
                }

                for (int r = rb; r < r_stop; r += step) {
                    for (int c = cb; c < c_stop; c += step) {
                        int acc = src[r][c];
                        if (r > 0) acc += src[r - 1][c];
                        if (c > 0) acc += src[r][c - 1];
                        if (r + 1 < rows) acc += src[r + 1][c];
                        if (c + 1 < cols) acc += src[r][c + 1];
                        dst[r][c] += acc;
                        ++updated;
                    }
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int updated = 0;
    int limit = rows < cols ? rows : cols;

    for (int r = 0; r < rows; ++r) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c0], vz, vl);
            c0 += (int)vl;
        }
    }

    for (int step = 2; step * step <= limit; ++step) {
        int block_jump = step * 4;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        for (int rb = step * 2; rb < rows; rb += block_jump) {
            int r_stop = rb + block_jump;
            if (r_stop > rows) {
                r_stop = rows;
            }

            for (int cb = step * 2; cb < cols; cb += block_jump) {
                int c_stop = cb + block_jump;
                if (c_stop > cols) {
                    c_stop = cols;
                }

                for (int r = rb; r < r_stop; r += step) {
                    int c = cb;

                    if (r + 1 < rows) {
                        const int *row = src[r];
                        const int *row_up = src[r - 1];
                        const int *row_down = src[r + 1];
                        int *dst_row = dst[r];

                        int c_vec_end = c_stop;
                        int cols_minus_1 = cols - 1;
                        if (c_vec_end > cols_minus_1) {
                            c_vec_end = cols_minus_1;
                        }

                        while (c < c_vec_end) {
                            int remain = (c_vec_end - c + step - 1) / step;
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

                            const int *p_center = row + c;
                            const int *p_up = row_up + c;
                            const int *p_down = row_down + c;
                            const int *p_left = row + c - 1;
                            const int *p_right = row + c + 1;
                            int *p_dst = dst_row + c;

                            vint32m1_t v_center = __riscv_vlse32_v_i32m1(p_center, byte_stride, vl);
                            vint32m1_t v_up = __riscv_vlse32_v_i32m1(p_up, byte_stride, vl);
                            vint32m1_t v_down = __riscv_vlse32_v_i32m1(p_down, byte_stride, vl);
                            vint32m1_t v_left = __riscv_vlse32_v_i32m1(p_left, byte_stride, vl);
                            vint32m1_t v_right = __riscv_vlse32_v_i32m1(p_right, byte_stride, vl);

                            vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                            v_acc = __riscv_vadd_vv_i32m1(v_acc, v_down, vl);
                            v_acc = __riscv_vadd_vv_i32m1(v_acc, v_left, vl);
                            v_acc = __riscv_vadd_vv_i32m1(v_acc, v_right, vl);

                            vint32m1_t v_old = __riscv_vlse32_v_i32m1(p_dst, byte_stride, vl);
                            vint32m1_t v_new = __riscv_vadd_vv_i32m1(v_old, v_acc, vl);
                            __riscv_vsse32_v_i32m1(p_dst, byte_stride, v_new, vl);

                            c += (int)vl * step;
                            updated += (int)vl;
                        }
                    }

                    for (; c < c_stop; c += step) {
                        int acc = src[r][c];
                        if (r > 0) acc += src[r - 1][c];
                        if (c > 0) acc += src[r][c - 1];
                        if (r + 1 < rows) acc += src[r + 1][c];
                        if (c + 1 < cols) acc += src[r][c + 1];
                        dst[r][c] += acc;
                        ++updated;
                    }
                }
            }
        }
    }

    return updated;
}
