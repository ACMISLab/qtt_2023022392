/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1395
 * Dataset record id: teacher::codenet_31e740df5be0dd66_variant_b::grounded_direct_v1
 * sample_id: codenet_31e740df5be0dd66_variant_b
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
int prune_and_block_sum(int rows, int cols, const int src[rows][cols], int mask[rows][cols], int min_neighbor_sum) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += src[rr][cc];
                }
            }
            if (local_sum < min_neighbor_sum) {
                mask[r][c] = 0;
            }
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            if (!mask[r][c]) {
                continue;
            }

            int rr = r + r;
            while (rr < rows) {
                mask[rr][c] = 0;
                rr += r;
            }

            int cc = c + c;
            while (cc < cols) {
                mask[r][cc] = 0;
                cc += c;
            }

            int k = 2;
            while (r * k < rows && c * k < cols) {
                mask[r * k][c * k] = 0;
                ++k;
            }
        }
    }

    int total = 0;
    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int block_sum = 0;
            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    if (mask[r][c]) {
                        block_sum += src[r][c];
                    }
                }
            }
            total += block_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_block_sum(int rows, int cols, const int src[rows][cols], int mask[rows][cols], int min_neighbor_sum)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int32_t *mrow = (int32_t *)&mask[r][0];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(mrow + c, ones, vl);
            c += (int)vl;
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == rows - 1) {
                for (int c = 0; c < cols; ++c) {
                    int local_sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += src[rr][cc];
                        }
                    }
                    if (local_sum < min_neighbor_sum) {
                        mask[r][c] = 0;
                    }
                }
                continue;
            }

            {
                int c = 0;
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += src[rr][cc];
                    }
                }
                if (local_sum < min_neighbor_sum) {
                    mask[r][c] = 0;
                }
            }

            {
                int c = cols - 1;
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += src[rr][cc];
                    }
                }
                if (local_sum < min_neighbor_sum) {
                    mask[r][c] = 0;
                }
            }

            const int32_t *rowm1 = (const int32_t *)&src[r - 1][0];
            const int32_t *row0 = (const int32_t *)&src[r][0];
            const int32_t *rowp1 = (const int32_t *)&src[r + 1][0];

            int c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t s = __riscv_vle32_v_i32m1(rowm1 + (c - 1), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(rowm1 + c, vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(rowm1 + (c + 1), vl), vl);

                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row0 + (c - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row0 + c, vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row0 + (c + 1), vl), vl);

                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(rowp1 + (c - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(rowp1 + c, vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(rowp1 + (c + 1), vl), vl);
                vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(s, (int32_t)min_neighbor_sum, vl);
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1_m(lt, (int32_t *)&mask[r][c], zeros, vl);

                c += (int)vl;
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += src[rr][cc];
                    }
                }
                if (local_sum < min_neighbor_sum) {
                    mask[r][c] = 0;
                }
            }
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            if (!mask[r][c]) {
                continue;
            }

            int rr = r + r;
            while (rr < rows) {
                mask[rr][c] = 0;
                rr += r;
            }

            int cc = c + c;
            while (cc < cols) {
                mask[r][cc] = 0;
                cc += c;
            }

            int k = 2;
            while (r * k < rows && c * k < cols) {
                mask[r * k][c * k] = 0;
                ++k;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int r = 0; r < rows; ++r) {
        const int32_t *srow = (const int32_t *)&src[r][0];
        const int32_t *mrow = (const int32_t *)&mask[r][0];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vs = __riscv_vle32_v_i32m1(srow + c, vl);
            vint32m1_t vm = __riscv_vle32_v_i32m1(mrow + c, vl);
            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
            vtotal = __riscv_vadd_vv_i32m1_m(keep, vtotal, vs, vl);
            c += (int)vl;
        }
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);

    return total;
}
