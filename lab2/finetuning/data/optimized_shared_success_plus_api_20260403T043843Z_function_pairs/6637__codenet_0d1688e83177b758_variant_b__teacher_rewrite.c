/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6637
 * Dataset record id: teacher::codenet_0d1688e83177b758_variant_b::grounded_direct_v1
 * sample_id: codenet_0d1688e83177b758_variant_b
 * split: val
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
void blockwise_prime_rank_neighborhood(
    int rows,
    int cols,
    const int matrix[rows][cols],
    const int prime_table[],
    int prime_count,
    int block_size,
    int out[rows][cols]
) {
    int br, bc, r, c, rr, cc;
    if (block_size < 1) {
        block_size = 1;
    }
    if (prime_count < 0) {
        prime_count = 0;
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int r0 = (r > 0) ? (r - 1) : 0;
                    int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

                    for (rr = r0; rr <= r1; ++rr) {
                        for (cc = c0; cc <= c1; ++cc) {
                            int v = matrix[rr][cc];
                            int i = 0;
                            if (prime_count > 0 && v >= prime_table[0]) {
                                for (; i + 1 < prime_count && prime_table[i + 1] <= v; ++i) {
                                }
                                i += 1;
                            }
                            sum += i;
                        }
                    }

                    out[r][c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_prime_rank_neighborhood(int rows, int cols, const int matrix[rows][cols], const int prime_table[], int prime_count, int block_size, int out[rows][cols])
{
    int br, bc, r, c, rr, cc;
    if (block_size < 1) {
        block_size = 1;
    }
    if (prime_count < 0) {
        prime_count = 0;
    }

    int first_prime = 0;
    if (prime_count > 0) {
        first_prime = prime_table[0];
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : 0;
                int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);

                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

                    for (rr = r0; rr <= r1; ++rr) {
                        for (cc = c0; cc <= c1; ++cc) {
                            int v = matrix[rr][cc];
                            int rank = 0;
                            if (prime_count > 0 && v >= first_prime) {
                                int idxp = 0;
                                int cnt = 0;
                                while (idxp < prime_count) {
                                    if (prime_table[idxp] > v) {
                                        break;
                                    }
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(prime_count - idxp));
                                    vint32m1_t vp = __riscv_vle32_v_i32m1(prime_table + idxp, vl);
                                    vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vp, v, vl);
                                    cnt += (int)__riscv_vcpop_m_b32(m, vl);
                                    if (prime_table[idxp + (int)vl - 1] > v) {
                                        break;
                                    }
                                    idxp += (int)vl;
                                }
                                rank = cnt;
                            }
                            sum += rank;
                        }
                    }

                    out[r][c] = sum;
                }
            }
        }
    }
}
