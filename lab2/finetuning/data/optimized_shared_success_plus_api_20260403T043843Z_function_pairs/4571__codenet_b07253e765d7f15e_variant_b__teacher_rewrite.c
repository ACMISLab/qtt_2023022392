/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4571
 * Dataset record id: teacher::codenet_b07253e765d7f15e_variant_b::grounded_direct_v1
 * sample_id: codenet_b07253e765d7f15e_variant_b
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
long long accumulate_block_neighbor_energy(const int *grid, int rows, int cols, int step, int block_size) {
    int br, bc, r, c;
    long long total = 0;

    if (!grid || rows < 3 || cols < 3 || step <= 0 || block_size <= 0) {
        return 0;
    }

    for (br = step; br < rows - 1; br += step) {
        int r_limit = br + block_size;
        if (r_limit > rows - 1) {
            r_limit = rows - 1;
        }

        for (bc = step; bc < cols - 1; bc += step) {
            int c_limit = bc + block_size;
            long long block_acc = 0;
            if (c_limit > cols - 1) {
                c_limit = cols - 1;
            }

            for (r = br; r < r_limit; ++r) {
                const int *row_up = grid + (r - 1) * cols;
                const int *row_mid = grid + r * cols;
                const int *row_dn = grid + (r + 1) * cols;

                for (c = bc; c < c_limit; ++c) {
                    int neighbor_sum = row_up[c] + row_dn[c] + row_mid[c - 1] + row_mid[c + 1];
                    block_acc += (long long)row_mid[c] * neighbor_sum;
                }
            }

            total += block_acc * step;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_neighbor_energy(const int *grid, int rows, int cols, int step, int block_size)
{
    int br, bc, r;
    long long total = 0;

    if (!grid || rows < 3 || cols < 3 || step <= 0 || block_size <= 0) {
        return 0;
    }

    for (br = step; br < rows - 1; br += step) {
        int r_limit = br + block_size;
        if (r_limit > rows - 1) {
            r_limit = rows - 1;
        }

        for (bc = step; bc < cols - 1; bc += step) {
            int c_limit = bc + block_size;
            if (c_limit > cols - 1) {
                c_limit = cols - 1;
            }

            int width = c_limit - bc;
            if (width <= 0) {
                continue;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)width);
            int chunk = (int)vl;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
            long long tail_acc = 0;

            for (r = br; r < r_limit; ++r) {
                const int *row_up = grid + (r - 1) * cols;
                const int *row_mid = grid + r * cols;
                const int *row_dn = grid + (r + 1) * cols;

                int c = bc;
                for (; c + chunk <= c_limit; c += chunk) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                    vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);

                    vint32m1_t vns = __riscv_vadd_vv_i32m1(vup, vdn, vl);
                    vns = __riscv_vadd_vv_i32m1(vns, vleft, vl);
                    vns = __riscv_vadd_vv_i32m1(vns, vright, vl);

                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vmid, vns, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                }

                for (; c < c_limit; ++c) {
                    int neighbor_sum = row_up[c] + row_dn[c] + row_mid[c - 1] + row_mid[c + 1];
                    tail_acc += (long long)row_mid[c] * neighbor_sum;
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
            long tmp[1];
            size_t vl1 = __riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_i64m1(tmp, vred, vl1);

            long long block_acc = (long long)tmp[0] + tail_acc;
            total += block_acc * (long long)step;
        }
    }

    return total;
}
