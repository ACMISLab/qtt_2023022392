/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2431
 * Dataset record id: teacher::codenet_5815ff3aa8c1161b_variant_b::grounded_direct_v1
 * sample_id: codenet_5815ff3aa8c1161b_variant_b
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
void neighborhood_relax_and_row_shift(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int rounds)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = src[r][c];
        }
    }

    if (rounds <= 0) {
        return;
    }

    int tmp[rows][cols];

    for (int it = 0; it < rounds; ++it) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = dst[r][c] * 2;
                int count = 2;

                if (r > 0) {
                    sum += dst[r - 1][c];
                    ++count;
                }
                if (r + 1 < rows) {
                    sum += dst[r + 1][c];
                    ++count;
                }
                if (c > 0) {
                    sum += dst[r][c - 1];
                    ++count;
                }
                if (c + 1 < cols) {
                    sum += dst[r][c + 1];
                    ++count;
                }

                tmp[r][c] = sum / count;
            }
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c + 1 < cols; ++c) {
                int upper_l = (r > 0) ? tmp[r - 1][c] : tmp[r][c];
                int upper_r = (r > 0) ? tmp[r - 1][c + 1] : tmp[r][c + 1];
                int score_l = tmp[r][c] + upper_l;
                int score_r = tmp[r][c + 1] + upper_r;

                if (score_l > score_r) {
                    int t = tmp[r][c];
                    tmp[r][c] = tmp[r][c + 1];
                    tmp[r][c + 1] = t;
                }
            }
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                dst[r][c] = tmp[r][c];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_relax_and_row_shift(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int rounds)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    if (rounds <= 0) {
        return;
    }

    int tmp[rows][cols];

    for (int it = 0; it < rounds; ++it) {
        for (int r = 0; r < rows; ++r) {
            if (cols == 1) {
                int sum = dst[r][0] * 2;
                int count = 2;
                if (r > 0) {
                    sum += dst[r - 1][0];
                    ++count;
                }
                if (r + 1 < rows) {
                    sum += dst[r + 1][0];
                    ++count;
                }
                tmp[r][0] = sum / count;
                continue;
            }

            {
                int sum = dst[r][0] * 2;
                int count = 2;
                if (r > 0) {
                    sum += dst[r - 1][0];
                    ++count;
                }
                if (r + 1 < rows) {
                    sum += dst[r + 1][0];
                    ++count;
                }
                sum += dst[r][1];
                ++count;
                tmp[r][0] = sum / count;
            }

            if (cols > 2) {
                const int32_t *rowp = (const int32_t *)&dst[r][0];
                const int32_t *upp = (r > 0) ? (const int32_t *)&dst[r - 1][0] : (const int32_t *)0;
                const int32_t *dnp = (r + 1 < rows) ? (const int32_t *)&dst[r + 1][0] : (const int32_t *)0;
                int count_mid = 4 + ((r > 0) ? 1 : 0) + ((r + 1 < rows) ? 1 : 0);

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(rowp + c, vl);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1(rowp + c - 1, vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(rowp + c + 1, vl);

                    vint32m1_t v_sum = __riscv_vmul_vx_i32m1(v_center, 2, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                    if (upp) {
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(upp + c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                    }
                    if (dnp) {
                        vint32m1_t v_dn = __riscv_vle32_v_i32m1(dnp + c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn, vl);
                    }

                    vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_sum, count_mid, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&tmp[r][c], v_out, vl);

                    c += (int)vl;
                }
            }

            {
                int c = cols - 1;
                int sum = dst[r][c] * 2;
                int count = 2;
                if (r > 0) {
                    sum += dst[r - 1][c];
                    ++count;
                }
                if (r + 1 < rows) {
                    sum += dst[r + 1][c];
                    ++count;
                }
                sum += dst[r][c - 1];
                ++count;
                tmp[r][c] = sum / count;
            }
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c + 1 < cols; ++c) {
                int upper_l = (r > 0) ? tmp[r - 1][c] : tmp[r][c];
                int upper_r = (r > 0) ? tmp[r - 1][c + 1] : tmp[r][c + 1];
                int score_l = tmp[r][c] + upper_l;
                int score_r = tmp[r][c + 1] + upper_r;

                if (score_l > score_r) {
                    int t = tmp[r][c];
                    tmp[r][c] = tmp[r][c + 1];
                    tmp[r][c + 1] = t;
                }
            }
        }

        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&tmp[r][c], vl);
                __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], v, vl);
                c += (int)vl;
            }
        }
    }
}
