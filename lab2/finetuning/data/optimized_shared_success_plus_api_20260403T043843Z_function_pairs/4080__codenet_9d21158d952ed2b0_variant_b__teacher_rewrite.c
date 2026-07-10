/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4080
 * Dataset record id: teacher::codenet_9d21158d952ed2b0_variant_b::grounded_direct_v1
 * sample_id: codenet_9d21158d952ed2b0_variant_b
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
void accumulate_prime_neighborhood_blocks(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) r_end = rows;
        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) c_end = cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    dst[r][c] = 0;
                }
            }
        }
    }

    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) r_end = rows;
        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int x = src[r][c];
                    if (x < 2) continue;

                    int is_prime = 1;
                    for (int d = 2; d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    if (!is_prime) continue;

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    for (int nr = r0; nr <= r1; ++nr) {
                        for (int nc = c0; nc <= c1; ++nc) {
                            sum += src[nr][nc];
                        }
                    }
                    dst[r][c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighborhood_blocks(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vz, vl);
            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int x = src[r][c];
            if (x < 2) {
                continue;
            }

            int is_prime = 1;
            for (int d = 2; d <= x / d; ++d) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
            if (!is_prime) {
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c0 + 1));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            for (int nr = r0; nr <= r1; ++nr) {
                vint32m1_t v = __riscv_vle32_v_i32m1(&src[nr][c0], vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            dst[r][c] = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }
}
