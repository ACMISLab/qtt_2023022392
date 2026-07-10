/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4357
 * Dataset record id: teacher::codenet_a77427cb350381ac_variant_b::grounded_direct_v1
 * sample_id: codenet_a77427cb350381ac_variant_b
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
int collect_dense_block_neighbor_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int *out_sums) {
    if (!matrix || !out_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_count = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int has_zero = 0;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (matrix[r * cols + c] == 0) {
                        has_zero = 1;
                        break;
                    }
                }
                if (has_zero) {
                    break;
                }
            }

            if (!has_zero) {
                int block_acc = 0;
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int local = matrix[r * cols + c];
                        if (r > 0) {
                            local += matrix[(r - 1) * cols + c];
                        }
                        if (r + 1 < rows) {
                            local += matrix[(r + 1) * cols + c];
                        }
                        if (c > 0) {
                            local += matrix[r * cols + (c - 1)];
                        }
                        if (c + 1 < cols) {
                            local += matrix[r * cols + (c + 1)];
                        }
                        block_acc += local;
                    }
                }
                out_sums[out_count++] = block_acc;
            }
        }
    }

    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_dense_block_neighbor_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int *out_sums)
{
    if (!matrix || !out_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_count = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int has_zero = 0;
            for (int r = br; r < r_end; ++r) {
                const int *row = matrix + r * cols;
                for (int c = bc; c < c_end; ++c) {
                    if (row[c] == 0) {
                        has_zero = 1;
                        break;
                    }
                }
                if (has_zero) {
                    break;
                }
            }

            if (!has_zero) {
                int block_acc = 0;

                for (int r = br; r < r_end; ++r) {
                    const int *row = matrix + r * cols;
                    const int *row_up = (r > 0) ? (matrix + (r - 1) * cols) : 0;
                    const int *row_dn = (r + 1 < rows) ? (matrix + (r + 1) * cols) : 0;

                    int vec_begin = (bc < 1) ? 1 : bc;
                    int vec_end = (c_end > (cols - 1)) ? (cols - 1) : c_end;

                    for (int c = bc; c < vec_begin; ++c) {
                        int local = row[c];
                        if (r > 0) local += row_up[c];
                        if (r + 1 < rows) local += row_dn[c];
                        if (c > 0) local += row[c - 1];
                        if (c + 1 < cols) local += row[c + 1];
                        block_acc += local;
                    }

                    const int n_vec = vec_end - vec_begin;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n_vec);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    int c = vec_begin;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vint32m1_t vlocal = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);

                        vlocal = __riscv_vadd_vv_i32m1(vlocal, vleft, vl);
                        vlocal = __riscv_vadd_vv_i32m1(vlocal, vright, vl);

                        if (r > 0) {
                            vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                            vlocal = __riscv_vadd_vv_i32m1(vlocal, vup, vl);
                        }
                        if (r + 1 < rows) {
                            vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                            vlocal = __riscv_vadd_vv_i32m1(vlocal, vdn, vl);
                        }

                        vacc = __riscv_vadd_vv_i32m1(vacc, vlocal, vl);

                        c += (int)vl;
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    int32_t lane0 = 0;
                    __riscv_vse32_v_i32m1(&lane0, vred, 1);
                    block_acc += (int)lane0;

                    for (int c2 = vec_end; c2 < c_end; ++c2) {
                        int local = row[c2];
                        if (r > 0) local += row_up[c2];
                        if (r + 1 < rows) local += row_dn[c2];
                        if (c2 > 0) local += row[c2 - 1];
                        if (c2 + 1 < cols) local += row[c2 + 1];
                        block_acc += local;
                    }
                }

                out_sums[out_count++] = block_acc;
            }
        }
    }

    return out_count;
}
