/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6644
 * Dataset record id: teacher::codenet_107d6487adfeb328_variant_b::grounded_direct_v1
 * sample_id: codenet_107d6487adfeb328_variant_b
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
int check_masked_matrix_neighborhood_order(
    int rows,
    int cols,
    const int matrix[rows][cols],
    const unsigned char used[rows][cols]
) {
    int ss = 0;
    int found = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int br = 0; br < rows && !found; br += 2) {
        for (int bc = 0; bc < cols && !found; bc += 3) {
            for (int r = br; r < br + 2 && r < rows && !found; ++r) {
                for (int c = bc; c < bc + 3 && c < cols; ++c) {
                    if (used[r][c] == 0) {
                        int acc = matrix[r][c];
                        if (r > 0) acc += matrix[r - 1][c];
                        if (c > 0) acc += matrix[r][c - 1];
                        if (r + 1 < rows) acc += matrix[r + 1][c];
                        if (c + 1 < cols) acc += matrix[r][c + 1];
                        ss = acc;
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    if (!found) {
        return 1;
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 3) {
            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 3 && c < cols; ++c) {
                    if (used[r][c] == 0) {
                        int acc = matrix[r][c];
                        if (r > 0) acc += matrix[r - 1][c];
                        if (c > 0) acc += matrix[r][c - 1];
                        if (r + 1 < rows) acc += matrix[r + 1][c];
                        if (c + 1 < cols) acc += matrix[r][c + 1];

                        if (acc < ss) {
                            return 0;
                        }
                        ss = acc;
                    }
                }
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_masked_matrix_neighborhood_order(int rows, int cols, const int matrix[rows][cols], const unsigned char used[rows][cols])
{
    int ss = 0;
    int found = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int br = 0; br < rows && !found; br += 2) {
        for (int bc = 0; bc < cols && !found; bc += 3) {
            int block_end = bc + 3;
            if (block_end > cols) {
                block_end = cols;
            }
            for (int r = br; r < br + 2 && r < rows && !found; ++r) {
                int c = bc;
                while (c < block_end && !found) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_end - c));
                    vint32m1_t accv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c], vl);

                    if (r > 0) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r - 1][c], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, upv, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t downv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r + 1][c], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, downv, vl);
                    }

                    int all_has_left = (c > 0);
                    int all_has_right = (c + (int)vl < cols);

                    if (all_has_left) {
                        vint32m1_t leftv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c - 1], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, leftv, vl);
                    }
                    if (all_has_right) {
                        vint32m1_t rightv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c + 1], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, rightv, vl);
                    }
                    for (size_t i = 0; i < vl; ++i) {
                        int cc = c + (int)i;
                        vint32m1_t sh = __riscv_vslidedown_vx_i32m1(accv, (size_t)i, vl);
                        int acc = __riscv_vmv_x_s_i32m1_i32(sh);

                        if (!all_has_left && cc > 0) {
                            acc += matrix[r][cc - 1];
                        }
                        if (!all_has_right && cc + 1 < cols) {
                            acc += matrix[r][cc + 1];
                        }

                        if (used[r][cc] == 0) {
                            ss = acc;
                            found = 1;
                            break;
                        }
                    }

                    c += (int)vl;
                }
            }
        }
    }

    if (!found) {
        return 1;
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 3) {
            int block_end = bc + 3;
            if (block_end > cols) {
                block_end = cols;
            }
            for (int r = br; r < br + 2 && r < rows; ++r) {
                int c = bc;
                while (c < block_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_end - c));
                    vint32m1_t accv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c], vl);

                    if (r > 0) {
                        vint32m1_t upv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r - 1][c], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, upv, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t downv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r + 1][c], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, downv, vl);
                    }

                    int all_has_left = (c > 0);
                    int all_has_right = (c + (int)vl < cols);

                    if (all_has_left) {
                        vint32m1_t leftv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c - 1], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, leftv, vl);
                    }
                    if (all_has_right) {
                        vint32m1_t rightv = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c + 1], vl);
                        accv = __riscv_vadd_vv_i32m1(accv, rightv, vl);
                    }
                    for (size_t i = 0; i < vl; ++i) {
                        int cc = c + (int)i;
                        if (used[r][cc] == 0) {
                            vint32m1_t sh = __riscv_vslidedown_vx_i32m1(accv, (size_t)i, vl);
                            int acc = __riscv_vmv_x_s_i32m1_i32(sh);

                            if (!all_has_left && cc > 0) {
                                acc += matrix[r][cc - 1];
                            }
                            if (!all_has_right && cc + 1 < cols) {
                                acc += matrix[r][cc + 1];
                            }

                            if (acc < ss) {
                                return 0;
                            }
                            ss = acc;
                        }
                    }

                    c += (int)vl;
                }
            }
        }
    }

    return 1;
}
