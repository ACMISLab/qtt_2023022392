/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1707
 * Dataset record id: teacher::codenet_3ca55276abe4bf05_variant_b::grounded_direct_v1
 * sample_id: codenet_3ca55276abe4bf05_variant_b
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
void compute_block_distance_map(const float *matrix, int rows, int cols,
                                const float *pattern, int p_rows, int p_cols,
                                float *dist_map) {
    if (!matrix || !pattern || !dist_map) return;
    if (rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0) return;
    if (p_rows > rows || p_cols > cols) return;

    int out_rows = rows - p_rows + 1;
    int out_cols = cols - p_cols + 1;

    for (int r = 0; r < out_rows; ++r) {
        for (int c = 0; c < out_cols; ++c) {
            float sum = 0.0f;
            for (int pr = 0; pr < p_rows; ++pr) {
                const float *m_ptr = matrix + (r + pr) * cols + c;
                const float *p_ptr = pattern + pr * p_cols;
                for (int pc = 0; pc < p_cols; ++pc) {
                    float diff = m_ptr[pc] - p_ptr[pc];
                    sum += diff * diff;
                }
            }
            dist_map[r * out_cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_distance_map(const float *matrix, int rows, int cols, const float *pattern, int p_rows, int p_cols, float *dist_map)
{
    if (!matrix || !pattern || !dist_map) return;
    if (rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0) return;
    if (p_rows > rows || p_cols > cols) return;

    int out_rows = rows - p_rows + 1;
    int out_cols = cols - p_cols + 1;
    const size_t vl = __riscv_vsetvl_e32m1((size_t)p_cols);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    const int vl_i = (int)vl;
    const int vec_end = p_cols - (p_cols % vl_i);

    for (int r = 0; r < out_rows; ++r) {
        for (int c = 0; c < out_cols; ++c) {
            vfloat32m1_t vacc = vzero;
            float tail_sum = 0.0f;
            for (int pr = 0; pr < p_rows; ++pr) {
                const float *m_ptr = matrix + (r + pr) * cols + c;
                const float *p_ptr = pattern + pr * p_cols;

                int pc = 0;
                for (; pc < vec_end; pc += vl_i) {
                    vfloat32m1_t vm = __riscv_vle32_v_f32m1(m_ptr + pc, vl);
                    vfloat32m1_t vp = __riscv_vle32_v_f32m1(p_ptr + pc, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vm, vp, vl);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vl);
                }
                for (; pc < p_cols; ++pc) {
                    float diff = m_ptr[pc] - p_ptr[pc];
                    tail_sum += diff * diff;
                }
            }
            vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
            dist_map[r * out_cols + c] = __riscv_vfmv_f_s_f32m1_f32(vsum) + tail_sum;
        }
    }
}
