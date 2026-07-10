/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1880
 * Dataset record id: teacher::codenet_43521324dabb85a1_variant_b::grounded_direct_v1
 * sample_id: codenet_43521324dabb85a1_variant_b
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
int matrix_block_suffix_score(int rows, int cols, const int a[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += 2) {
        int br_end = br + 2;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int bc_end = bc + 2;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                for (int c = bc; c < bc_end; ++c) {
                    int item = a[r][c];
                    int smaller_suffix = 0;

                    for (int rr = r; rr < rows; ++rr) {
                        int start_c = (rr == r) ? (c + 1) : 0;
                        for (int cc = start_c; cc < cols; ++cc) {
                            if (a[rr][cc] < item) {
                                ++smaller_suffix;
                            }
                        }
                    }

                    int neighborhood_sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            neighborhood_sum += a[nr][nc];
                        }
                    }

                    out[r][c] = neighborhood_sum + smaller_suffix;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_suffix_score(int rows, int cols, const int a[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);

    for (int br = 0; br < rows; br += 2) {
        int br_end = br + 2;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int bc_end = bc + 2;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                for (int c = bc; c < bc_end; ++c) {
                    int item = a[r][c];
                    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

                    for (int rr = r; rr < rows; ++rr) {
                        int start_c = (rr == r) ? (c + 1) : 0;
                        int remaining = cols - start_c;
                        const int32_t *p = (const int32_t *)&a[rr][start_c];

                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                            vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v, item, vl);
                            vcount = __riscv_vadd_vx_i32m1_m(m, vcount, 1, vl);
                            p += (int)vl;
                            remaining -= (int)vl;
                        }
                    }

                    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);
                    vint32m1_t vsmaller = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero32, vlmax);
                    int32_t smaller_suffix = 0;
                    __riscv_vse32_v_i32m1(&smaller_suffix, vsmaller, 1);

                    int neighborhood_sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            neighborhood_sum += a[nr][nc];
                        }
                    }

                    out[r][c] = neighborhood_sum + (int)smaller_suffix;
                }
            }
        }
    }

    return 0;
}
