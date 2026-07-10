/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2665
 * Dataset record id: teacher::codenet_61df20c6cd283f92_variant_b::grounded_direct_v1
 * sample_id: codenet_61df20c6cd283f92_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int compute_block_neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int total = 0;
    int prev_block_sum = 0;
    int has_prev = 0;

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int bi = 0;
            int block_sum = 0;

            while (bi < block_h && br + bi < rows) {
                const int *row = matrix + (br + bi) * stride;
                int bj = 0;

                while (bj < block_w && bc + bj < cols) {
                    int c = bc + bj;
                    int center = row[c];
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int down = (br + bi + 1 < rows) ? matrix[(br + bi + 1) * stride + c] : center;

                    int dx = right - center;
                    int dy = down - center;
                    if (dx < 0) dx = -dx;
                    if (dy < 0) dy = -dy;

                    block_sum += center + dx + dy;
                    bj++;
                }
                bi++;
            }

            int cur = block_sum;
            if (cur < 0) cur = -cur;

            if (!has_prev) {
                total += cur;
                has_prev = 1;
            } else {
                int x = prev_block_sum;
                int y = cur;
                if (x < 0) x = -x;

                if (x == 0) {
                    total += y;
                } else if (y == 0) {
                    total += x;
                } else {
                    while (y != 0) {
                        int rem = x % y;
                        x = y;
                        y = rem;
                    }
                    total += x;
                }
            }

            prev_block_sum = block_sum;
            bc += block_w;
        }
        br += block_h;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int total = 0;
    int prev_block_sum = 0;
    int has_prev = 0;

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int max_i = block_h;
            if (br + max_i > rows) {
                max_i = rows - br;
            }

            int max_j = block_w;
            if (bc + max_j > cols) {
                max_j = cols - bc;
            }

            vint32m1_t vacc = vzero;
            int tail_sum = 0;

            for (int bi = 0; bi < max_i; ++bi) {
                const int *row = matrix + (br + bi) * stride + bc;
                const int has_down = (br + bi + 1 < rows);
                const int *down_row = matrix + (br + bi + 1) * stride + bc;

                int vec_j = max_j;
                if (bc + max_j == cols) {
                    vec_j = max_j - 1;
                }

                int bj = 0;
                while (bj < vec_j) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_j - bj));

                    const vint32m1_t vcenter = __riscv_vle32_v_i32m1(row + bj, vl);
                    const vint32m1_t vright = __riscv_vle32_v_i32m1(row + bj + 1, vl);
                    const vint32m1_t vdown =
                        has_down ? __riscv_vle32_v_i32m1(down_row + bj, vl) : vcenter;

                    vint32m1_t vdx = __riscv_vsub_vv_i32m1(vright, vcenter, vl);
                    vint32m1_t vdx_neg = __riscv_vneg_v_i32m1(vdx, vl);
                    vdx = __riscv_vmax_vv_i32m1(vdx, vdx_neg, vl);

                    vint32m1_t vdy = __riscv_vsub_vv_i32m1(vdown, vcenter, vl);
                    vint32m1_t vdy_neg = __riscv_vneg_v_i32m1(vdy, vl);
                    vdy = __riscv_vmax_vv_i32m1(vdy, vdy_neg, vl);

                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vcenter, vdx, vl);
                    vtmp = __riscv_vadd_vv_i32m1(vtmp, vdy, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vtmp, vl);

                    bj += (int)vl;
                }

                if (bc + max_j == cols) {
                    const int center = row[max_j - 1];
                    const int down = has_down ? down_row[max_j - 1] : center;
                    int dy = down - center;
                    if (dy < 0) {
                        dy = -dy;
                    }
                    tail_sum += center + dy;
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int block_sum = __riscv_vmv_x_s_i32m1_i32(vred) + tail_sum;

            {
                int cur = block_sum;
                if (cur < 0) cur = -cur;

                if (!has_prev) {
                    total += cur;
                    has_prev = 1;
                } else {
                    int x = prev_block_sum;
                    int y = cur;
                    if (x < 0) x = -x;

                    if (x == 0) {
                        total += y;
                    } else if (y == 0) {
                        total += x;
                    } else {
                        while (y != 0) {
                            int rem = x % y;
                            x = y;
                            y = rem;
                        }
                        total += x;
                    }
                }
            }

            prev_block_sum = block_sum;
            bc += block_w;
        }
        br += block_h;
    }

    return total;
}
