/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1854
 * Dataset record id: teacher::codenet_425fd7bcef3c641c_variant_b::grounded_direct_v1
 * sample_id: codenet_425fd7bcef3c641c_variant_b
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
int accumulate_block_laplacian(const int *mat, int rows, int cols, int stride, int block) {
    if (!mat || rows < 3 || cols < 3 || block <= 0 || stride < cols) {
        return 0;
    }

    int total = 0;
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

            int block_acc = 0;
            for (int r = br; r < r_end; ++r) {
                const int *row = mat + r * stride;
                const int *row_up = row - stride;
                const int *row_dn = row + stride;

                for (int c = bc; c < c_end; ++c) {
                    int center = row[c];
                    int neighbor_sum = row_up[c] + row_dn[c] + row[c - 1] + row[c + 1];
                    int diff = neighbor_sum - 4 * center;
                    block_acc += diff * diff;
                }
            }

            total += block_acc * block;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_block_laplacian(const int *mat, int rows, int cols, int stride, int block)
{
    if (!mat || rows < 3 || cols < 3 || block <= 0 || stride < cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int total = 0;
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

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int r = br; r < r_end; ++r) {
                const int *row = mat + r * stride;
                const int *row_up = row - stride;
                const int *row_dn = row + stride;

                int c = bc;
                while (c < c_end) {
                    uint32_t rem = (uint32_t)(c_end - c);
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

                    vint32m1_t v_center = __riscv_vle32_v_i32m1_m(m, row + c, vlmax);
                    vint32m1_t v_up = __riscv_vle32_v_i32m1_m(m, row_up + c, vlmax);
                    vint32m1_t v_dn = __riscv_vle32_v_i32m1_m(m, row_dn + c, vlmax);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1_m(m, row + c - 1, vlmax);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1_m(m, row + c + 1, vlmax);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up, v_dn, vlmax);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vlmax);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vlmax);

                    vint32m1_t v4c = __riscv_vmul_vx_i32m1(v_center, 4, vlmax);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_sum, v4c, vlmax);
                    vint32m1_t vsq = __riscv_vmul_vv_i32m1(vdiff, vdiff, vlmax);

                    vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsq, vlmax);
                    c += (int)vlmax;
                }
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int block_acc = (int)__riscv_vmv_x_s_i32m1_i32(red);
            total += block_acc * block;
        }
    }

    return total;
}
