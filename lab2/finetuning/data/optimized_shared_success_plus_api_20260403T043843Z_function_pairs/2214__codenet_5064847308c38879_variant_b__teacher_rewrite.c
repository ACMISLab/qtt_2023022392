/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2214
 * Dataset record id: teacher::codenet_5064847308c38879_variant_b::grounded_direct_v1
 * sample_id: codenet_5064847308c38879_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void blocked_neighbor_sum_2d(const float *input, float *output, int rows, int cols, int in_stride, int out_stride, int block_rows, int block_cols) {
    int br, bc, r, c;

    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) r_end = rows;

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) c_end = cols;

            for (r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r2 = (r + 1 < rows) ? (r + 1) : r;

                const float *row0 = input + r0 * in_stride;
                const float *row1 = input + r * in_stride;
                const float *row2 = input + r2 * in_stride;
                float *out_row = output + r * out_stride;

                for (c = bc; c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c2 = (c + 1 < cols) ? (c + 1) : c;

                    float sum = row0[c0] + row0[c] + row0[c2]
                              + row1[c0] + row1[c] + row1[c2]
                              + row2[c0] + row2[c] + row2[c2];

                    out_row[c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_sum_2d(const float *input, float *output, int rows, int cols, int in_stride, int out_stride, int block_rows, int block_cols)
{
    int br, bc, r, c;

    if (rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax_i = (int)vlmax;

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) r_end = rows;

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) c_end = cols;

            for (r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r2 = (r + 1 < rows) ? (r + 1) : r;

                const float *row0 = input + r0 * in_stride;
                const float *row1 = input + r * in_stride;
                const float *row2 = input + r2 * in_stride;
                float *out_row = output + r * out_stride;

                int start = bc;
                int vec_end = c_end;
                if (start < 1) start = 1;
                if (vec_end > cols - 1) vec_end = cols - 1;

                if (bc == 0) {
                    float s0 = row0[0] + row0[0] + row0[(cols > 1) ? 1 : 0]
                             + row1[0] + row1[0] + row1[(cols > 1) ? 1 : 0]
                             + row2[0] + row2[0] + row2[(cols > 1) ? 1 : 0];
                    out_row[0] = s0;
                }

                c = start;
                for (; c + vlmax_i <= vec_end; c += vlmax_i) {
                    size_t vl = vlmax;

                    vfloat32m1_t r0l = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
                    vfloat32m1_t r0m = __riscv_vle32_v_f32m1(row0 + c, vl);
                    vfloat32m1_t r0r = __riscv_vle32_v_f32m1(row0 + c + 1, vl);

                    vfloat32m1_t r1l = __riscv_vle32_v_f32m1(row1 + c - 1, vl);
                    vfloat32m1_t r1m = __riscv_vle32_v_f32m1(row1 + c, vl);
                    vfloat32m1_t r1r = __riscv_vle32_v_f32m1(row1 + c + 1, vl);

                    vfloat32m1_t r2l = __riscv_vle32_v_f32m1(row2 + c - 1, vl);
                    vfloat32m1_t r2m = __riscv_vle32_v_f32m1(row2 + c, vl);
                    vfloat32m1_t r2r = __riscv_vle32_v_f32m1(row2 + c + 1, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(r0l, r0m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r0r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2r, vl);

                    __riscv_vse32_v_f32m1(out_row + c, sum, vl);
                }

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vfloat32m1_t r0l = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
                    vfloat32m1_t r0m = __riscv_vle32_v_f32m1(row0 + c, vl);
                    vfloat32m1_t r0r = __riscv_vle32_v_f32m1(row0 + c + 1, vl);

                    vfloat32m1_t r1l = __riscv_vle32_v_f32m1(row1 + c - 1, vl);
                    vfloat32m1_t r1m = __riscv_vle32_v_f32m1(row1 + c, vl);
                    vfloat32m1_t r1r = __riscv_vle32_v_f32m1(row1 + c + 1, vl);

                    vfloat32m1_t r2l = __riscv_vle32_v_f32m1(row2 + c - 1, vl);
                    vfloat32m1_t r2m = __riscv_vle32_v_f32m1(row2 + c, vl);
                    vfloat32m1_t r2r = __riscv_vle32_v_f32m1(row2 + c + 1, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(r0l, r0m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r0r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r1r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, r2r, vl);

                    __riscv_vse32_v_f32m1(out_row + c, sum, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c2 = (c + 1 < cols) ? (c + 1) : c;
                    float sum = row0[c0] + row0[c] + row0[c2]
                              + row1[c0] + row1[c] + row1[c2]
                              + row2[c0] + row2[c] + row2[c2];
                    out_row[c] = sum;
                }
            }
        }
    }
}
