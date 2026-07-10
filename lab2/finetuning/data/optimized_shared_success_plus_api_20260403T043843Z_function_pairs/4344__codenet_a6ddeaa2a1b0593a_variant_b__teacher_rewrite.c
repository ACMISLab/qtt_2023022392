/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4344
 * Dataset record id: teacher::codenet_a6ddeaa2a1b0593a_variant_b::grounded_direct_v1
 * sample_id: codenet_a6ddeaa2a1b0593a_variant_b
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
int count_neighbor_value_pairs(const int *matrix, int rows, int cols, int stride, int radius) {
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || radius < 1) {
        return 0;
    }

    int total_pairs = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int center = matrix[i * stride + j];

            int r_begin = i - radius;
            int r_end = i + radius;
            int c_begin = j - radius;
            int c_end = j + radius;

            if (r_begin < 0) r_begin = 0;
            if (c_begin < 0) c_begin = 0;
            if (r_end >= rows) r_end = rows - 1;
            if (c_end >= cols) c_end = cols - 1;

            for (int r = r_begin; r <= r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (int c = c_begin; c <= c_end; ++c) {
                    if ((r != i || c != j) && row_ptr[c] == center) {
                        total_pairs++;
                    }
                }
            }
        }
    }

    return total_pairs;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighbor_value_pairs(const int *matrix, int rows, int cols, int stride, int radius)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || radius < 1) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int total_pairs = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int center = matrix[i * stride + j];

            int r_begin = i - radius;
            int r_end = i + radius;
            int c_begin = j - radius;
            int c_end = j + radius;

            if (r_begin < 0) r_begin = 0;
            if (c_begin < 0) c_begin = 0;
            if (r_end >= rows) r_end = rows - 1;
            if (c_end >= cols) c_end = cols - 1;

            for (int r = r_begin; r <= r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                vint32m1_t vacc = vzero;
                for (int c = c_begin; c <= c_end;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c + 1));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, center, vl);
                    vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);

                    if (r == i && j >= c && j < c + (int)vl) {
                        const uint32_t pos = (uint32_t)(j - c);
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vbool32_t msame = __riscv_vmseq_vx_u32m1_b32(vid, pos, vl);
                        vcnt = __riscv_vmerge_vvm_i32m1(vcnt, vzero, msame, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
                    c += (int)vl;
                }

                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                total_pairs += __riscv_vmv_x_s_i32m1_i32(vsum);
            }
        }
    }

    return total_pairs;
}
