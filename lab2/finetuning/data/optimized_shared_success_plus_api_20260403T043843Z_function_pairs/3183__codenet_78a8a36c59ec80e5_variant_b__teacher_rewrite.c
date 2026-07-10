/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3183
 * Dataset record id: teacher::codenet_78a8a36c59ec80e5_variant_b::grounded_direct_v1
 * sample_id: codenet_78a8a36c59ec80e5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int expand_wave_block_sums(
    int rows,
    int cols,
    const int input[rows][cols],
    int steps,
    int jump,
    int start_row,
    int start_col,
    unsigned char visited[rows][cols],
    int accum[rows][cols],
    int queue_r[],
    int queue_c[],
    int next_r[],
    int next_c[]
) {
    if (rows <= 0 || cols <= 0 || steps <= 0 || jump < 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            visited[r][c] = 0;
            accum[r][c] = 0;
        }
    }

    int *curr_r = queue_r;
    int *curr_c = queue_c;
    int *nxt_r = next_r;
    int *nxt_c = next_c;

    int curr_len = 1;
    curr_r[0] = start_row;
    curr_c[0] = start_col;
    visited[start_row][start_col] = 1;
    int visited_count = 1;

    for (int step = 0; step < steps && curr_len > 0; ++step) {
        int next_len = 0;

        for (int i = 0; i < curr_len; ++i) {
            int cr = curr_r[i];
            int cc = curr_c[i];

            int r0 = cr - jump;
            int r1 = cr + jump;
            int c0 = cc - jump;
            int c1 = cc + jump;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int local_sum = 0;

            for (int br = r0; br <= r1; br += 2) {
                int br_end = br + 1;
                if (br_end > r1) br_end = r1;

                for (int bc = c0; bc <= c1; bc += 2) {
                    int bc_end = bc + 1;
                    if (bc_end > c1) bc_end = c1;

                    for (int r = br; r <= br_end; ++r) {
                        for (int c = bc; c <= bc_end; ++c) {
                            local_sum += input[r][c];
                            if (visited[r][c] == 0) {
                                visited[r][c] = 1;
                                nxt_r[next_len] = r;
                                nxt_c[next_len] = c;
                                ++next_len;
                                ++visited_count;
                            }
                        }
                    }
                }
            }

            accum[cr][cc] = local_sum;
        }

        int *tmp = curr_r;
        curr_r = nxt_r;
        nxt_r = tmp;

        tmp = curr_c;
        curr_c = nxt_c;
        nxt_c = tmp;

        curr_len = next_len;
    }

    return visited_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_wave_block_sums(int rows, int cols, const int input[rows][cols], int steps, int jump, int start_row, int start_col, unsigned char visited[rows][cols], int accum[rows][cols], int queue_r[], int queue_c[], int next_r[], int next_c[]) {
    if (rows <= 0 || cols <= 0 || steps <= 0 || jump < 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&accum[r][c], vzero, vl);
            c += (int)vl;
        }
    }
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1((uint8_t *)&visited[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    int *curr_r = queue_r;
    int *curr_c = queue_c;
    int *nxt_r = next_r;
    int *nxt_c = next_c;

    int curr_len = 1;
    curr_r[0] = start_row;
    curr_c[0] = start_col;
    visited[start_row][start_col] = 1;
    int visited_count = 1;

    for (int step = 0; step < steps && curr_len > 0; ++step) {
        int next_len = 0;

        for (int i = 0; i < curr_len; ++i) {
            int cr = curr_r[i];
            int cc = curr_c[i];

            int r0 = cr - jump;
            int r1 = cr + jump;
            int c0 = cc - jump;
            int c1 = cc + jump;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int local_sum = 0;
            const int width = c1 - c0 + 1;
            if (width > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)width);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                int tail_sum = 0;

                for (int r = r0; r <= r1; ++r) {
                    int off = 0;
                    for (; off + (int)vl <= width; off += (int)vl) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(&input[r][c0 + off], vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    }
                    for (; off < width; ++off) {
                        tail_sum += input[r][c0 + off];
                    }
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, vred, 1);
                local_sum = (int)tmp + tail_sum;
            }

            for (int br = r0; br <= r1; br += 2) {
                int br_end = br + 1;
                if (br_end > r1) br_end = r1;

                for (int bc = c0; bc <= c1; bc += 2) {
                    int bc_end = bc + 1;
                    if (bc_end > c1) bc_end = c1;

                    for (int r = br; r <= br_end; ++r) {
                        for (int c = bc; c <= bc_end; ++c) {
                            if (visited[r][c] == 0) {
                                visited[r][c] = 1;
                                nxt_r[next_len] = r;
                                nxt_c[next_len] = c;
                                ++next_len;
                                ++visited_count;
                            }
                        }
                    }
                }
            }

            accum[cr][cc] = local_sum;
        }

        int *tmp = curr_r;
        curr_r = nxt_r;
        nxt_r = tmp;

        tmp = curr_c;
        curr_c = nxt_c;
        nxt_c = tmp;

        curr_len = next_len;
    }

    return visited_count;
}
