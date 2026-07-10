/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5198
 * Dataset record id: teacher::codenet_ce13505b5bab9354_variant_b::grounded_direct_v1
 * sample_id: codenet_ce13505b5bab9354_variant_b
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
int blocked_neighborhood_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols], int block, int threshold)
{
    if (rows < 3 || cols < 3 || block <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r][c] = 0;
        }
    }

    int count = 0;
    for (int br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum =
                        in[r - 1][c - 1] + in[r - 1][c] + in[r - 1][c + 1] +
                        in[r][c - 1] + in[r][c] + in[r][c + 1] +
                        in[r + 1][c - 1] + in[r + 1][c] + in[r + 1][c + 1];

                    out[r][c] = sum - in[r][c];
                    if (out[r][c] >= threshold) {
                        ++count;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols], int block, int threshold)
{
    if (rows < 3 || cols < 3 || block <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&out[r][c], vz, vl);
            c += (int)vl;
        }
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t vcnt = vzero;

    for (int br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const int *row_m1 = &in[r - 1][0];
                    const int *row_0 = &in[r][0];
                    const int *row_p1 = &in[r + 1][0];

                    vint32m1_t top_l = __riscv_vle32_v_i32m1(&row_m1[c - 1], vl);
                    vint32m1_t top_c = __riscv_vle32_v_i32m1(&row_m1[c], vl);
                    vint32m1_t top_r = __riscv_vle32_v_i32m1(&row_m1[c + 1], vl);

                    vint32m1_t mid_l = __riscv_vle32_v_i32m1(&row_0[c - 1], vl);
                    vint32m1_t mid_r = __riscv_vle32_v_i32m1(&row_0[c + 1], vl);

                    vint32m1_t bot_l = __riscv_vle32_v_i32m1(&row_p1[c - 1], vl);
                    vint32m1_t bot_c = __riscv_vle32_v_i32m1(&row_p1[c], vl);
                    vint32m1_t bot_r = __riscv_vle32_v_i32m1(&row_p1[c + 1], vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(top_l, top_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, top_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_r, vl);

                    int *dst = &out[r][c];
                    __riscv_vse32_v_i32m1(dst, sum, vl);

                    vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(sum, threshold, vl);
                    vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, mge, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, inc, vl);

                    c += (int)vl;
                }
            }
        }
    }

    __riscv_vsetvl_e32m1(vl_acc);
    vint32m1_t cnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_acc);
    int32_t count32 = 0;
    __riscv_vse32_v_i32m1(&count32, cnt_red, 1);
    return (int)count32;
}
