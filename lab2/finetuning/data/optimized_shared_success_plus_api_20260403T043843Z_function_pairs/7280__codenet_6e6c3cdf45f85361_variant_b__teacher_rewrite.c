/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7280
 * Dataset record id: teacher::codenet_6e6c3cdf45f85361_variant_b::grounded_direct_v1
 * sample_id: codenet_6e6c3cdf45f85361_variant_b
 * split: test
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
int count_target_row_picks_4x4(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 4 || cols < 4) {
        return 0;
    }

    int total = 0;

    for (int br = 0; br <= rows - 4; ++br) {
        for (int bc = 0; bc <= cols - 4; ++bc) {
            const int *row0 = matrix + (br + 0) * cols + bc;
            const int *row1 = matrix + (br + 1) * cols + bc;
            const int *row2 = matrix + (br + 2) * cols + bc;
            const int *row3 = matrix + (br + 3) * cols + bc;

            int minv[4];
            int maxv[4];

            for (int r = 0; r < 4; ++r) {
                const int *row = matrix + (br + r) * cols + bc;
                int mn = row[0];
                int mx = row[0];
                for (int c = 1; c < 4; ++c) {
                    int v = row[c];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                minv[r] = mn;
                maxv[r] = mx;
            }

            for (int a = 0; a < 4; ++a) {
                int s0 = row0[a];
                if (target < s0 + minv[1] + minv[2] + minv[3]) continue;
                if (target > s0 + maxv[1] + maxv[2] + maxv[3]) continue;

                for (int b = 0; b < 4; ++b) {
                    int s1 = s0 + row1[b];
                    if (target < s1 + minv[2] + minv[3]) continue;
                    if (target > s1 + maxv[2] + maxv[3]) continue;

                    for (int c = 0; c < 4; ++c) {
                        int s2 = s1 + row2[c];
                        if (target < s2 + minv[3]) continue;
                        if (target > s2 + maxv[3]) continue;

                        for (int d = 0; d < 4; ++d) {
                            if (s2 + row3[d] == target) {
                                ++total;
                            }
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_row_picks_4x4(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 4 || cols < 4) {
        return 0;
    }

    int total = 0;

    for (int br = 0; br <= rows - 4; ++br) {
        for (int bc = 0; bc <= cols - 4; ++bc) {
            const int *row0 = matrix + (br + 0) * cols + bc;
            const int *row1 = matrix + (br + 1) * cols + bc;
            const int *row2 = matrix + (br + 2) * cols + bc;
            const int *row3 = matrix + (br + 3) * cols + bc;

            int minv[4];
            int maxv[4];

            for (int r = 0; r < 4; ++r) {
                const int *row = matrix + (br + r) * cols + bc;
                int mn = row[0];
                int mx = row[0];
                for (int c = 1; c < 4; ++c) {
                    int v = row[c];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                minv[r] = mn;
                maxv[r] = mx;
            }

            size_t vl = __riscv_vsetvl_e32m1(4);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vrow3 = __riscv_vle32_v_i32m1((const int32_t *)row3, vl);
            vint32m1_t vcnt = vzero;

            for (int a = 0; a < 4; ++a) {
                int s0 = row0[a];
                if (target < s0 + minv[1] + minv[2] + minv[3]) continue;
                if (target > s0 + maxv[1] + maxv[2] + maxv[3]) continue;

                for (int b = 0; b < 4; ++b) {
                    int s1 = s0 + row1[b];
                    if (target < s1 + minv[2] + minv[3]) continue;
                    if (target > s1 + maxv[2] + maxv[3]) continue;

                    for (int c = 0; c < 4; ++c) {
                        int s2 = s1 + row2[c];
                        if (target < s2 + minv[3]) continue;
                        if (target > s2 + maxv[3]) continue;

                        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vrow3, (int32_t)s2, vl);
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, (int32_t)target, vl);
                        vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                        vcnt = __riscv_vadd_vv_i32m1(vcnt, vone, vl);
                    }
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
            total += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    return total;
}
