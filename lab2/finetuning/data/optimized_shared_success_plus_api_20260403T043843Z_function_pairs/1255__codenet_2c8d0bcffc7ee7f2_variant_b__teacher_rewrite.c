/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1255
 * Dataset record id: teacher::codenet_2c8d0bcffc7ee7f2_variant_b::grounded_direct_v1
 * sample_id: codenet_2c8d0bcffc7ee7f2_variant_b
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
int count_target_2x2_windows(const int *grid, int rows, int cols, int target, int *window_flags) {
    int total = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int out_cols = cols - 1;
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = 0; dr < 2; ++dr) {
                for (int dc = 0; dc < 2; ++dc) {
                    sum += grid[(r + dr) * cols + (c + dc)];
                }
            }
            if (sum == target) {
                window_flags[r * out_cols + c] = 1;
                ++total;
            } else {
                window_flags[r * out_cols + c] = 0;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_windows(const int *grid, int rows, int cols, int target, int *window_flags)
{
    int total = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int out_cols = cols - 1;
    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = grid + r * cols;
        const int *row1 = row0 + cols;
        int *out = window_flags + r * out_cols;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_cols);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 0; c < out_cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            vint32m1_t sums = __riscv_vadd_vv_i32m1(s0, s1, vl);

            vbool32_t mmatch = __riscv_vmseq_vx_i32m1_b32(sums, target, vl);
            vint32m1_t vflags = __riscv_vmv_v_x_i32m1(0, vl);
            vflags = __riscv_vmerge_vxm_i32m1(vflags, 1, mmatch, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + c), vflags, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vflags, vl);

            c += (int)vl;
        }

        vint32m1_t vtot0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vtot0, vlmax);
        total += (int)__riscv_vmv_x_s_i32m1_i32(vtot);
    }

    return total;
}
