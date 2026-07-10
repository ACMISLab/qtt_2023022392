/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4074
 * Dataset record id: teacher::codenet_9d0ad8a3d4d428af_variant_b::grounded_direct_v1
 * sample_id: codenet_9d0ad8a3d4d428af_variant_b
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
int count_blocked_2x2_sum_matches(int rows, int cols, const int matrix[rows][cols], int target) {
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    const int block = 16;

    for (int br = 0; br < rows - 1; br += block) {
        int r_limit = br + block;
        if (r_limit > rows - 1) {
            r_limit = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block) {
            int c_limit = bc + block;
            if (c_limit > cols - 1) {
                c_limit = cols - 1;
            }

            for (int r = br; r < r_limit; ++r) {
                for (int c = bc; c < c_limit; ++c) {
                    int sum = matrix[r][c] + matrix[r][c + 1]
                            + matrix[r + 1][c] + matrix[r + 1][c + 1];
                    if (sum == target) {
                        count++;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_blocked_2x2_sum_matches(int rows, int cols, const int matrix[rows][cols], int target)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    const int block = 16;

    for (int br = 0; br < rows - 1; br += block) {
        int r_limit = br + block;
        if (r_limit > rows - 1) {
            r_limit = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block) {
            int c_limit = bc + block;
            if (c_limit > cols - 1) {
                c_limit = cols - 1;
            }

            for (int r = br; r < r_limit; ++r) {
                int c = bc;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(c_limit - bc));
                vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);
                vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
                while (c < c_limit) {
                    int remaining = c_limit - c;
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remaining);

                    const int *row0 = &matrix[r][c];
                    const int *row1 = &matrix[r + 1][c];

                    vint32m1_t v00 = __riscv_vle32_v_i32m1(row0, vl);
                    vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                    vint32m1_t v10 = __riscv_vle32_v_i32m1(row1, vl);
                    vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + 1, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(vzero, 1u, meq, vl);
                    vcnt = __riscv_vadd_vv_u32m1(vcnt, vhit, vl);

                    c += (int)vl;
                }

                size_t vlred = __riscv_vsetvl_e32m1(vlmax);
                vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlred);
                uint32_t hits = 0;
                size_t one = __riscv_vsetvl_e32m1(1);
                __riscv_vse32_v_u32m1(&hits, vred, one);
                count += (int)hits;
            }
        }
    }

    return count;
}
