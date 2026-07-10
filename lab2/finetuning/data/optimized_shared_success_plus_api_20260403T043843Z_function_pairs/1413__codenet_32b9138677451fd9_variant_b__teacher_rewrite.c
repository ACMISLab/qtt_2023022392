/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1413
 * Dataset record id: teacher::codenet_32b9138677451fd9_variant_b::grounded_direct_v1
 * sample_id: codenet_32b9138677451fd9_variant_b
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
int extract_monotone_band_scores(const int *matrix, int rows, int cols, int stride, int window, int *scores, int max_scores) {
    if (matrix == 0 || scores == 0) {
        return 0;
    }
    if (rows < 2 || cols < 2 || stride < cols || window < 2 || window > cols || max_scores <= 0) {
        return 0;
    }

    int written = 0;
    int step = window;

    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + window <= cols; c += step) {
            int top_sorted = 1;
            int bottom_sorted = 1;

            for (int k = 0; k + 1 < window; ++k) {
                int top_cur = matrix[r * stride + c + k];
                int top_next = matrix[r * stride + c + k + 1];
                int bot_cur = matrix[(r + 1) * stride + c + k];
                int bot_next = matrix[(r + 1) * stride + c + k + 1];

                if (top_cur > top_next) {
                    top_sorted = 0;
                }
                if (bot_cur > bot_next) {
                    bottom_sorted = 0;
                }
            }

            if (top_sorted && bottom_sorted) {
                int acc = 0;
                for (int k = 0; k < window; ++k) {
                    acc += matrix[r * stride + c + k];
                    acc += matrix[(r + 1) * stride + c + k];
                }

                scores[written] = acc;
                ++written;
                if (written >= max_scores) {
                    return written;
                }
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_monotone_band_scores(const int *matrix, int rows, int cols, int stride, int window, int *scores, int max_scores)
{
    if (matrix == 0 || scores == 0) {
        return 0;
    }
    if (rows < 2 || cols < 2 || stride < cols || window < 2 || window > cols || max_scores <= 0) {
        return 0;
    }

    int written = 0;
    int step = window;

    for (int r = 0; r + 1 < rows; ++r) {
        const int *top_row_i = matrix + r * stride;
        const int *bot_row_i = matrix + (r + 1) * stride;

        for (int c = 0; c + window <= cols; c += step) {
            const int32_t *top_ptr = (const int32_t *)(top_row_i + c);
            const int32_t *bot_ptr = (const int32_t *)(bot_row_i + c);

            int top_sorted = 1;
            int bottom_sorted = 1;
            for (int off = 0; off + 1 < window; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(window - 1 - off));

                vint32m1_t t0 = __riscv_vle32_v_i32m1(top_ptr + off, vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(top_ptr + off + 1, vl);
                vint32m1_t b0 = __riscv_vle32_v_i32m1(bot_ptr + off, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(bot_ptr + off + 1, vl);

                vbool32_t mt = __riscv_vmsgt_vv_i32m1_b32(t0, t1, vl);
                vbool32_t mb = __riscv_vmsgt_vv_i32m1_b32(b0, b1, vl);

                if (__riscv_vcpop_m_b32(mt, vl) != 0) {
                    top_sorted = 0;
                }
                if (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    bottom_sorted = 0;
                }

                if (!(top_sorted | bottom_sorted)) {
                    break;
                }

                off += (int)vl;
            }

            if (top_sorted && bottom_sorted) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)window);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                int off = 0;
                for (; off + (int)vl <= window; off += (int)vl) {
                    vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr + off, vl);
                    vint32m1_t vbot = __riscv_vle32_v_i32m1(bot_ptr + off, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbot, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int acc = (int)__riscv_vmv_x_s_i32m1_i32(vred);

                for (; off < window; ++off) {
                    acc += (int)top_ptr[off] + (int)bot_ptr[off];
                }

                scores[written] = acc;
                ++written;
                if (written >= max_scores) {
                    return written;
                }
            }
        }
    }

    return written;
}
