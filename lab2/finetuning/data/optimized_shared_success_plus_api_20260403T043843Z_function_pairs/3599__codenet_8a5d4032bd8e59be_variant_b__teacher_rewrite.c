/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3599
 * Dataset record id: teacher::codenet_8a5d4032bd8e59be_variant_b::grounded_direct_v1
 * sample_id: codenet_8a5d4032bd8e59be_variant_b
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
int neighborhood_prime_blocks(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r, c, dr, dc;
    int accepted_blocks = 0;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r][c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; r += 2) {
        for (c = 1; c < cols - 1; c += 2) {
            long long sum = 0;
            int is_prime = 1;

            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    sum += src[r + dr][c + dc];
                }
            }

            if (sum < 0) {
                sum = -sum;
            }

            if (sum < 2) {
                is_prime = 0;
            } else if (sum > 2 && (sum % 2) == 0) {
                is_prime = 0;
            } else if (sum != 2) {
                long long j;
                for (j = 3; j <= sum / j; j += 2) {
                    if ((sum % j) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            if (is_prime) {
                ++accepted_blocks;
                for (dr = -1; dr <= 1; ++dr) {
                    for (dc = -1; dc <= 1; ++dc) {
                        int rr = r + dr;
                        int cc = c + dc;
                        dst[rr][cc] += src[rr][cc] - src[r][c];
                    }
                }
            } else {
                for (dr = -1; dr <= 1; ++dr) {
                    for (dc = -1; dc <= 1; ++dc) {
                        int rr = r + dr;
                        int cc = c + dc;
                        dst[rr][cc] -= (src[rr][cc] & 1) ? 1 : 2;
                    }
                }
            }
        }
    }

    return accepted_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_prime_blocks(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r, c, dr, dc;
    int accepted_blocks = 0;

    for (r = 0; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; r += 2) {
        for (c = 1; c < cols - 1; c += 2) {
            long long sum = 0;
            int is_prime = 1;

            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    sum += src[r + dr][c + dc];
                }
            }

            if (sum < 0) {
                sum = -sum;
            }

            if (sum < 2) {
                is_prime = 0;
            } else if (sum > 2 && (sum % 2) == 0) {
                is_prime = 0;
            } else if (sum != 2) {
                long long j;
                for (j = 3; j <= sum / j; j += 2) {
                    if ((sum % j) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            if (is_prime) {
                int center = src[r][c];
                ++accepted_blocks;
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    size_t vl = __riscv_vsetvl_e32m1(3);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(&src[rr][c - 1], vl);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(&dst[rr][c - 1], vl);
                    vint32m1_t vdelta = __riscv_vadd_vx_i32m1(vsrc, -center, vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vdelta, vl);
                    __riscv_vse32_v_i32m1(&dst[rr][c - 1], vout, vl);
                }
            } else {
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    size_t vl = __riscv_vsetvl_e32m1(3);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(&src[rr][c - 1], vl);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(&dst[rr][c - 1], vl);
                    vint32m1_t vlsb = __riscv_vand_vx_i32m1(vsrc, 1, vl);
                    vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vl);
                    vint32m1_t vsub = __riscv_vsub_vv_i32m1(vtwo, vlsb, vl);
                    vint32m1_t vout = __riscv_vsub_vv_i32m1(vdst, vsub, vl);
                    __riscv_vse32_v_i32m1(&dst[rr][c - 1], vout, vl);
                }
            }
        }
    }

    return accepted_blocks;
}
