/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3385
 * Dataset record id: teacher::codenet_80c98cad2c0fd6d5_variant_b::grounded_direct_v1
 * sample_id: codenet_80c98cad2c0fd6d5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void matrix_neighborhood_rebalance(const int *input, int rows, int cols, int *output) {
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int acc = 0;
            int cnt = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += row_ptr[cc];
                    ++cnt;
                }
            }

            int center = input[r * cols + c];
            int mixed = acc - center + (center * cnt) / 2;
            output[r * cols + c] = mixed / cnt;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = output + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_rebalance(const int *input, int rows, int cols, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    int use_vector = (input != output && rows > 2 && cols > 2);

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        if (use_vector && r > 0 && r + 1 < rows) {
            {
                int c = 0;
                int c0 = 0;
                int c1 = (cols > 1) ? 1 : 0;
                int acc = 0;
                int cnt = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = input + rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += row_ptr[cc];
                        ++cnt;
                    }
                }
                int center = input[r * cols + c];
                int mixed = acc - center + (center * cnt) / 2;
                output[r * cols + c] = mixed / cnt;
            }

            int c = 1;
            int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                const int32_t *top = (const int32_t *)(input + (r - 1) * cols + c);
                const int32_t *mid = (const int32_t *)(input + r * cols + c);
                const int32_t *bot = (const int32_t *)(input + (r + 1) * cols + c);

                vint32m1_t t_l = __riscv_vle32_v_i32m1(top - 1, vl);
                vint32m1_t t_m = __riscv_vle32_v_i32m1(top, vl);
                vint32m1_t t_r = __riscv_vle32_v_i32m1(top + 1, vl);

                vint32m1_t m_l = __riscv_vle32_v_i32m1(mid - 1, vl);
                vint32m1_t m_m = __riscv_vle32_v_i32m1(mid, vl);
                vint32m1_t m_r = __riscv_vle32_v_i32m1(mid + 1, vl);

                vint32m1_t b_l = __riscv_vle32_v_i32m1(bot - 1, vl);
                vint32m1_t b_m = __riscv_vle32_v_i32m1(bot, vl);
                vint32m1_t b_r = __riscv_vle32_v_i32m1(bot + 1, vl);

                vint32m1_t sum0 = __riscv_vadd_vv_i32m1(t_l, t_m, vl);
                sum0 = __riscv_vadd_vv_i32m1(sum0, t_r, vl);

                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(m_l, m_m, vl);
                sum1 = __riscv_vadd_vv_i32m1(sum1, m_r, vl);

                vint32m1_t sum2 = __riscv_vadd_vv_i32m1(b_l, b_m, vl);
                sum2 = __riscv_vadd_vv_i32m1(sum2, b_r, vl);

                vint32m1_t acc_v = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
                acc_v = __riscv_vadd_vv_i32m1(acc_v, sum2, vl);

                vint32m1_t center = m_m;
                vint32m1_t center_mul = __riscv_vmul_vx_i32m1(center, 9, vl);
                vint32m1_t center_half = __riscv_vdiv_vx_i32m1(center_mul, 2, vl);

                vint32m1_t mixed = __riscv_vsub_vv_i32m1(acc_v, center, vl);
                mixed = __riscv_vadd_vv_i32m1(mixed, center_half, vl);

                vint32m1_t out_v = __riscv_vdiv_vx_i32m1(mixed, 9, vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + r * cols + c), out_v, vl);

                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                int c0 = (c_last > 0) ? (c_last - 1) : c_last;
                int c1 = c_last;
                int acc = 0;
                int cnt = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = input + rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += row_ptr[cc];
                        ++cnt;
                    }
                }
                int center = input[r * cols + c_last];
                int mixed = acc - center + (center * cnt) / 2;
                output[r * cols + c_last] = mixed / cnt;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int acc = 0;
                int cnt = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = input + rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += row_ptr[cc];
                        ++cnt;
                    }
                }

                int center = input[r * cols + c];
                int mixed = acc - center + (center * cnt) / 2;
                output[r * cols + c] = mixed / cnt;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = output + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }
}
