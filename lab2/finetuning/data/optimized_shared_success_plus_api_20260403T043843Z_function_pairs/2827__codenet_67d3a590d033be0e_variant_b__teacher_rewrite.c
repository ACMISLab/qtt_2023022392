/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2827
 * Dataset record id: teacher::codenet_67d3a590d033be0e_variant_b::grounded_direct_v1
 * sample_id: codenet_67d3a590d033be0e_variant_b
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
long long count_increasing_quadruples_in_blocks(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    long long total = 0;

    for (int br = 0; br + block_h <= rows; ++br) {
        for (int bc = 0; bc + block_w <= cols; ++bc) {
            int freq[10] = {0};

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (br + r) * stride + bc;
                for (int c = 0; c < block_w; ++c) {
                    int v = row_ptr[c];
                    if (v >= 0 && v < 10) {
                        ++freq[v];
                    }
                }
            }

            for (int a = 0; a < 7; ++a) {
                if (!freq[a]) continue;
                for (int b = a + 1; b < 8; ++b) {
                    if (!freq[b]) continue;
                    for (int c = b + 1; c < 9; ++c) {
                        if (!freq[c]) continue;
                        for (int d = c + 1; d < 10; ++d) {
                            if (!freq[d]) continue;
                            total += (long long)freq[a] * freq[b] * freq[c] * freq[d];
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
long long count_increasing_quadruples_in_blocks(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    long long total = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br + block_h <= rows; ++br) {
        for (int bc = 0; bc + block_w <= cols; ++bc) {
            vint32m1_t acc0 = vzero;
            vint32m1_t acc1 = vzero;
            vint32m1_t acc2 = vzero;
            vint32m1_t acc3 = vzero;
            vint32m1_t acc4 = vzero;
            vint32m1_t acc5 = vzero;
            vint32m1_t acc6 = vzero;
            vint32m1_t acc7 = vzero;
            vint32m1_t acc8 = vzero;
            vint32m1_t acc9 = vzero;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (br + r) * stride + bc;
                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                    vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
                    vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(v, 3, vl);
                    vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(v, 4, vl);
                    vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(v, 5, vl);
                    vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(v, 6, vl);
                    vbool32_t m7 = __riscv_vmseq_vx_i32m1_b32(v, 7, vl);
                    vbool32_t m8 = __riscv_vmseq_vx_i32m1_b32(v, 8, vl);
                    vbool32_t m9 = __riscv_vmseq_vx_i32m1_b32(v, 9, vl);

                    acc0 = __riscv_vadd_vx_i32m1_m(m0, acc0, 1, vl);
                    acc1 = __riscv_vadd_vx_i32m1_m(m1, acc1, 1, vl);
                    acc2 = __riscv_vadd_vx_i32m1_m(m2, acc2, 1, vl);
                    acc3 = __riscv_vadd_vx_i32m1_m(m3, acc3, 1, vl);
                    acc4 = __riscv_vadd_vx_i32m1_m(m4, acc4, 1, vl);
                    acc5 = __riscv_vadd_vx_i32m1_m(m5, acc5, 1, vl);
                    acc6 = __riscv_vadd_vx_i32m1_m(m6, acc6, 1, vl);
                    acc7 = __riscv_vadd_vx_i32m1_m(m7, acc7, 1, vl);
                    acc8 = __riscv_vadd_vx_i32m1_m(m8, acc8, 1, vl);
                    acc9 = __riscv_vadd_vx_i32m1_m(m9, acc9, 1, vl);

                    c += (int)vl;
                }
            }

            int freq[10];
            freq[0] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc0, vzero, vlmax));
            freq[1] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc1, vzero, vlmax));
            freq[2] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc2, vzero, vlmax));
            freq[3] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc3, vzero, vlmax));
            freq[4] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc4, vzero, vlmax));
            freq[5] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc5, vzero, vlmax));
            freq[6] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc6, vzero, vlmax));
            freq[7] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc7, vzero, vlmax));
            freq[8] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc8, vzero, vlmax));
            freq[9] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc9, vzero, vlmax));

            for (int a = 0; a < 7; ++a) {
                if (!freq[a]) continue;
                for (int b = a + 1; b < 8; ++b) {
                    if (!freq[b]) continue;
                    for (int c = b + 1; c < 9; ++c) {
                        if (!freq[c]) continue;
                        for (int d = c + 1; d < 10; ++d) {
                            if (!freq[d]) continue;
                            total += (long long)freq[a] * freq[b] * freq[c] * freq[d];
                        }
                    }
                }
            }
        }
    }

    return total;
}
