/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0412
 * Dataset record id: teacher::codenet_08d6652f1c67205c_variant_b::grounded_direct_v1
 * sample_id: codenet_08d6652f1c67205c_variant_b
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
long long max_centrosymmetric_neighborhood_sum(const int *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    long long best_sum = (long long)matrix[0];
    int center_r = 0;

    while (center_r < rows) {
        int center_c = 0;

        while (center_c < cols) {
            long long current_sum = (long long)matrix[center_r * stride + center_c];
            if (current_sum > best_sum) {
                best_sum = current_sum;
            }

            int radius = 0;
            while (1) {
                int next_radius = radius + 1;
                if (center_r - next_radius < 0 || center_r + next_radius >= rows ||
                    center_c - next_radius < 0 || center_c + next_radius >= cols) {
                    break;
                }

                int valid = 1;
                int dr = -next_radius;
                while (dr <= next_radius && valid) {
                    int dc = -next_radius;
                    while (dc <= next_radius) {
                        if (dr == -next_radius || dr == next_radius || dc == -next_radius || dc == next_radius) {
                            int r1 = center_r + dr;
                            int c1 = center_c + dc;
                            int r2 = center_r - dr;
                            int c2 = center_c - dc;
                            if (matrix[r1 * stride + c1] != matrix[r2 * stride + c2]) {
                                valid = 0;
                                break;
                            }
                        }
                        dc += 1;
                    }
                    dr += 1;
                }

                if (!valid) {
                    break;
                }

                long long ring_sum = 0;
                int k = -next_radius;
                while (k <= next_radius) {
                    ring_sum += (long long)matrix[(center_r - next_radius) * stride + (center_c + k)];
                    ring_sum += (long long)matrix[(center_r + next_radius) * stride + (center_c + k)];
                    k += 1;
                }

                k = -next_radius + 1;
                while (k <= next_radius - 1) {
                    ring_sum += (long long)matrix[(center_r + k) * stride + (center_c - next_radius)];
                    ring_sum += (long long)matrix[(center_r + k) * stride + (center_c + next_radius)];
                    k += 1;
                }

                current_sum += ring_sum;
                if (current_sum > best_sum) {
                    best_sum = current_sum;
                }

                radius = next_radius;
            }

            center_c += 1;
        }

        center_r += 1;
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_centrosymmetric_neighborhood_sum(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    long long best_sum = (long long)matrix[0];
    int center_r = 0;

    while (center_r < rows) {
        int center_c = 0;

        while (center_c < cols) {
            long long current_sum = (long long)matrix[center_r * stride + center_c];
            if (current_sum > best_sum) {
                best_sum = current_sum;
            }

            int radius = 0;
            while (1) {
                int next_radius = radius + 1;
                if (center_r - next_radius < 0 || center_r + next_radius >= rows ||
                    center_c - next_radius < 0 || center_c + next_radius >= cols) {
                    break;
                }

                long long ring_sum = 0;
                int valid = 1;
                int top_row = center_r - next_radius;
                int bottom_row = center_r + next_radius;
                int left_col = center_c - next_radius;
                int right_col = center_c + next_radius;
                int len = next_radius * 2 + 1;

                {
                    int done = 0;
                    while (done < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - done));

                        const int32_t *top_ptr = (const int32_t *)(matrix + top_row * stride + left_col + done);
                        const int32_t *bot_ptr =
                            (const int32_t *)(matrix + bottom_row * stride + (right_col - done));

                        vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl);
                        vint32m1_t vbot = __riscv_vlse32_v_i32m1(bot_ptr, -(ptrdiff_t)sizeof(int), vl);

                        vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(vtop, vbot, vl);
                        if (__riscv_vcpop_m_b32(eq, vl) != vl) {
                            valid = 0;
                            break;
                        }

                        vint32m1_t pair_sum = __riscv_vadd_vv_i32m1(vtop, vbot, vl);
                        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(pair_sum, vacc, vl);
                        int64_t part[1];
                        __riscv_vse64_v_i64m1(part, vred, 1);
                        ring_sum += (long long)part[0];

                        done += (int)vl;
                    }
                }

                if (valid) {
                    int side_len = len - 2;
                    if (side_len > 0) {
                        int start_row = top_row + 1;
                        int end_row = bottom_row - 1;
                        ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                        int done = 0;

                        while (done < side_len) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(side_len - done));

                            const int32_t *left_ptr =
                                (const int32_t *)(matrix + (start_row + done) * stride + left_col);
                            const int32_t *right_ptr =
                                (const int32_t *)(matrix + (end_row - done) * stride + right_col);

                            vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, row_byte_stride, vl);
                            vint32m1_t vright = __riscv_vlse32_v_i32m1(right_ptr, -row_byte_stride, vl);

                            vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(vleft, vright, vl);
                            if (__riscv_vcpop_m_b32(eq, vl) != vl) {
                                valid = 0;
                                break;
                            }

                            vint32m1_t pair_sum = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                            vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(pair_sum, vacc, vl);
                            int64_t part[1];
                            __riscv_vse64_v_i64m1(part, vred, 1);
                            ring_sum += (long long)part[0];

                            done += (int)vl;
                        }
                    }
                }

                if (!valid) {
                    break;
                }

                current_sum += ring_sum;
                if (current_sum > best_sum) {
                    best_sum = current_sum;
                }

                radius = next_radius;
            }

            center_c += 1;
        }

        center_r += 1;
    }

    return best_sum;
}
