/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4666
 * Dataset record id: teacher::codenet_b4c2cd36f033cedf_variant_b::grounded_direct_v1
 * sample_id: codenet_b4c2cd36f033cedf_variant_b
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
void block_prime_neighbor_sum(const int *input, int rows, int cols, int in_stride, int *output, int out_stride) {
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *in_row = input + rr * in_stride;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int x = in_row[cc];
                            int is_prime = 1;

                            if (x < 2) {
                                is_prime = 0;
                            } else {
                                for (int d = 2; d <= x / d; ++d) {
                                    if (x % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }

                            if (is_prime) {
                                sum += x;
                            }
                        }
                    }

                    output[r * out_stride + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_prime_neighbor_sum(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int buf0[cols];
        int buf1[cols];
        int buf2[cols];
        int *valid_rows[3];
        int valid_count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int *dst = (valid_count == 0) ? buf0 : (valid_count == 1 ? buf1 : buf2);
            const int *in_row = input + rr * in_stride;
            for (int c = 0; c < cols; ++c) {
                int x = in_row[c];
                int is_prime = 1;
                if (x < 2) {
                    is_prime = 0;
                } else {
                    for (int d = 2; d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                dst[c] = is_prime ? x : 0;
            }
            valid_rows[valid_count++] = dst;
        }

        int *out_row = output + r * out_stride;

        if (cols == 1) {
            int s0 = 0;
            for (int i = 0; i < valid_count; ++i) {
                s0 += valid_rows[i][0];
            }
            out_row[0] = s0;
            continue;
        }

        int edge_left = 0;
        int edge_right = 0;
        for (int i = 0; i < valid_count; ++i) {
            const int *p = valid_rows[i];
            edge_left += p[0] + p[1];
            edge_right += p[cols - 2] + p[cols - 1];
        }
        out_row[0] = edge_left;
        out_row[cols - 1] = edge_right;

        size_t c = 1;
        while (c < (size_t)(cols - 1)) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1) - c);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int i = 0; i < valid_count; ++i) {
                const int *p = valid_rows[i];
                vint32m1_t vleft = __riscv_vle32_v_i32m1(p + c - 1, vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(p + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(p + c + 1, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            __riscv_vse32_v_i32m1(out_row + c, vacc, vl);
            c += vl;
        }
    }
}
