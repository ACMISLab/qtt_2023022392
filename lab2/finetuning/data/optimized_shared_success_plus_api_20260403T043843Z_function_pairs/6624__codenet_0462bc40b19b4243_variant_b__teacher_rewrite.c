/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6624
 * Dataset record id: teacher::codenet_0462bc40b19b4243_variant_b::grounded_direct_v1
 * sample_id: codenet_0462bc40b19b4243_variant_b
 * split: val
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
int summarize_block_conflicts(const int *matrix, int rows, int cols, int stride, int *out, int out_stride) {
    if (matrix == 0 || out == 0 || rows < 2 || cols < 2 || stride < cols) {
        return -1;
    }

    int block_rows = rows / 2;
    int block_cols = cols / 2;
    if (out_stride < block_cols) {
        return -1;
    }

    int conflict_count = 0;
    for (int br = 0; br < block_rows; ++br) {
        for (int bc = 0; bc < block_cols; ++bc) {
            int r = br * 2;
            int c = bc * 2;

            int cell[4];
            cell[0] = matrix[r * stride + c];
            cell[1] = matrix[r * stride + (c + 1)];
            cell[2] = matrix[(r + 1) * stride + c];
            cell[3] = matrix[(r + 1) * stride + (c + 1)];

            int local_sum = cell[0] + cell[1] + cell[2] + cell[3];
            int duplicate_pairs = 0;

            for (int i = 0; i < 3; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    if (cell[i] == cell[j]) {
                        duplicate_pairs++;
                    }
                }
            }

            if (duplicate_pairs > 0) {
                conflict_count++;
                out[br * out_stride + bc] = local_sum + duplicate_pairs;
            } else {
                out[br * out_stride + bc] = local_sum;
            }
        }
    }

    return conflict_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_block_conflicts(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    if (matrix == 0 || out == 0 || rows < 2 || cols < 2 || stride < cols) {
        return -1;
    }

    int block_rows = rows / 2;
    int block_cols = cols / 2;
    if (out_stride < block_cols) {
        return -1;
    }

    ptrdiff_t col_byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vconf_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < block_rows; ++br) {
        int r = br * 2;
        const int *row0 = matrix + r * stride;
        const int *row1 = matrix + (r + 1) * stride;
        int *out_row = out + br * out_stride;

        for (int bc = 0; bc < block_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - bc));

            const int *b0 = row0 + bc * 2;
            const int *b1 = row1 + bc * 2;

            vint32m1_t v0 = __riscv_vlse32_v_i32m1(b0, col_byte_stride, vl);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1(b0 + 1, col_byte_stride, vl);
            vint32m1_t v2 = __riscv_vlse32_v_i32m1(b1, col_byte_stride, vl);
            vint32m1_t v3 = __riscv_vlse32_v_i32m1(b1 + 1, col_byte_stride, vl);

            vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

            vint32m1_t vdup = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
            vbool32_t m02 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
            vbool32_t m03 = __riscv_vmseq_vv_i32m1_b32(v0, v3, vl);
            vbool32_t m12 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
            vbool32_t m13 = __riscv_vmseq_vv_i32m1_b32(v1, v3, vl);
            vbool32_t m23 = __riscv_vmseq_vv_i32m1_b32(v2, v3, vl);

            vdup = __riscv_vadd_vx_i32m1_m(m01, vdup, 1, vl);
            vdup = __riscv_vadd_vx_i32m1_m(m02, vdup, 1, vl);
            vdup = __riscv_vadd_vx_i32m1_m(m03, vdup, 1, vl);
            vdup = __riscv_vadd_vx_i32m1_m(m12, vdup, 1, vl);
            vdup = __riscv_vadd_vx_i32m1_m(m13, vdup, 1, vl);
            vdup = __riscv_vadd_vx_i32m1_m(m23, vdup, 1, vl);

            vbool32_t mconf = __riscv_vmsne_vx_i32m1_b32(vdup, 0, vl);
            vconf_acc = __riscv_vadd_vx_i32m1_m(mconf, vconf_acc, 1, vl);

            vint32m1_t vout = __riscv_vadd_vv_i32m1(vsum, vdup, vl);
            __riscv_vse32_v_i32m1(out_row + bc, vout, vl);

            bc += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vconf_acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
