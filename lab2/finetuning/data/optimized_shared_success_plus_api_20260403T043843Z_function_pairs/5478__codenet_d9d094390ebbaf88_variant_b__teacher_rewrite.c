/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5478
 * Dataset record id: teacher::codenet_d9d094390ebbaf88_variant_b::grounded_direct_v1
 * sample_id: codenet_d9d094390ebbaf88_variant_b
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
int block_prime_neighborhood_score(int rows, int cols, const int matrix[rows][cols], int score[rows][cols]) {
    int total = 0;
    int br, bc, r, c, rr, cc;

    for (br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int acc = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (rr = r0; rr <= r1; ++rr) {
                        for (cc = c0; cc <= c1; ++cc) {
                            int num = matrix[rr][cc];
                            int is_prime = 0;

                            if (num == 2) {
                                is_prime = 1;
                            } else if (num > 2 && (num & 1)) {
                                int d;
                                is_prime = 1;
                                for (d = 3; d <= num / d; d += 2) {
                                    if (num % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }

                            acc += is_prime;
                        }
                    }

                    score[r][c] = acc;
                    total += acc;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_prime_neighborhood_score(int rows, int cols, const int matrix[rows][cols], int score[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int num = matrix[r][c];
            int is_prime = 0;

            if (num == 2) {
                is_prime = 1;
            } else if (num > 2 && (num & 1)) {
                is_prime = 1;
                for (int d = 3; d <= num / d; d += 2) {
                    if (num % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            score[r][c] = is_prime;
        }
    }

    int prev_row[cols];
    int curr_row[cols];
    int next_row[cols];

    size_t copy_idx = 0;
    while (copy_idx < (size_t)cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
        vint32m1_t v = __riscv_vle32_v_i32m1(&score[0][copy_idx], vl);
        __riscv_vse32_v_i32m1(curr_row + copy_idx, v, vl);
        copy_idx += vl;
    }

    if (rows > 1) {
        copy_idx = 0;
        while (copy_idx < (size_t)cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(&score[1][copy_idx], vl);
            __riscv_vse32_v_i32m1(next_row + copy_idx, v, vl);
            copy_idx += vl;
        }
    } else {
        copy_idx = 0;
        while (copy_idx < (size_t)cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(curr_row + copy_idx, vl);
            __riscv_vse32_v_i32m1(next_row + copy_idx, v, vl);
            copy_idx += vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *row0 = (r > 0) ? prev_row : (const int *)0;
        const int *row1 = curr_row;
        const int *row2 = (r + 1 < rows) ? next_row : (const int *)0;

        int left = 0;
        if (row0) {
            left += row0[0];
            if (cols > 1) {
                left += row0[1];
            }
        }
        left += row1[0];
        if (cols > 1) {
            left += row1[1];
        }
        if (row2) {
            left += row2[0];
            if (cols > 1) {
                left += row2[1];
            }
        }
        score[r][0] = left;
        total += left;

        if (cols > 2) {
            size_t c = 1;
            size_t interior_end = (size_t)(cols - 1);
            size_t vlmax = __riscv_vsetvl_e32m1(interior_end - c);
            vint32m1_t vrowsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1(interior_end - c);
                vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vl);

                if (row0) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row0 + c - 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row0 + c, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                }

                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row1 + c - 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row1 + c, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row1 + c + 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                }

                if (row2) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row2 + c - 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row2 + c, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                    v = __riscv_vle32_v_i32m1(row2 + c + 1, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, v, vl);
                }

                __riscv_vse32_v_i32m1(&score[r][c], vtot, vl);
                vrowsum = __riscv_vadd_vv_i32m1(vrowsum, vtot, vl);

                c += vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vrowsum, vzero, vlmax);
            int chunk_sum = 0;
            __riscv_vse32_v_i32m1(&chunk_sum, vred, 1);
            total += chunk_sum;
        }

        if (cols > 1) {
            int last = cols - 1;
            int before_last = cols - 2;
            int right = 0;

            if (row0) {
                right += row0[before_last];
                right += row0[last];
            }
            right += row1[before_last];
            right += row1[last];
            if (row2) {
                right += row2[before_last];
                right += row2[last];
            }

            score[r][last] = right;
            total += right;
        }

        if (r + 1 < rows) {
            copy_idx = 0;
            while (copy_idx < (size_t)cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
                vint32m1_t v = __riscv_vle32_v_i32m1(curr_row + copy_idx, vl);
                __riscv_vse32_v_i32m1(prev_row + copy_idx, v, vl);
                copy_idx += vl;
            }

            copy_idx = 0;
            while (copy_idx < (size_t)cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
                vint32m1_t v = __riscv_vle32_v_i32m1(next_row + copy_idx, vl);
                __riscv_vse32_v_i32m1(curr_row + copy_idx, v, vl);
                copy_idx += vl;
            }

            if (r + 2 < rows) {
                copy_idx = 0;
                while (copy_idx < (size_t)cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)cols - copy_idx);
                    vint32m1_t v = __riscv_vle32_v_i32m1(&score[r + 2][copy_idx], vl);
                    __riscv_vse32_v_i32m1(next_row + copy_idx, v, vl);
                    copy_idx += vl;
                }
            }
        }
    }

    return total;
}
