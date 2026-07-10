/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4335
 * Dataset record id: teacher::codenet_a616817ca654815b_variant_b::grounded_direct_v1
 * sample_id: codenet_a616817ca654815b_variant_b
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
int check_dual_channel_neighborhood_order(const int *matrix, const unsigned char *channel, int rows, int cols, long long *sum_left, long long *sum_right) {
    if (matrix == 0 || channel == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long left_total = 0;
    long long right_total = 0;
    long long last_left = 0;
    long long last_right = 0;
    int left_seen = 0;
    int right_seen = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long neighborhood = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood += matrix[rr * cols + cc];
                }
            }

            int idx = r * cols + c;
            if (channel[idx]) {
                if (left_seen && neighborhood < last_left) {
                    return 0;
                }
                last_left = neighborhood;
                left_seen = 1;
                left_total += neighborhood;
            } else {
                if (right_seen && neighborhood < last_right) {
                    return 0;
                }
                last_right = neighborhood;
                right_seen = 1;
                right_total += neighborhood;
            }
        }
    }

    if (sum_left) {
        *sum_left = left_total;
    }
    if (sum_right) {
        *sum_right = right_total;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int check_dual_channel_neighborhood_order(const int *matrix, const unsigned char *channel, int rows, int cols,
                                         long long *sum_left, long long *sum_right)
{
    if (matrix == 0 || channel == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long last_left = 0;
    long long last_right = 0;
    int left_seen = 0;
    int right_seen = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            long long neighborhood = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    neighborhood += (long long)matrix[rr_base + cc];
                }
            }

            int idx = row_base + c;
            if (channel[idx]) {
                if (left_seen && neighborhood < last_left) {
                    return 0;
                }
                last_left = neighborhood;
                left_seen = 1;
            } else {
                if (right_seen && neighborhood < last_right) {
                    return 0;
                }
                last_right = neighborhood;
                right_seen = 1;
            }
        }
    }

    long long left_total = 0;
    long long right_total = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            if (r == 0 || r == rows - 1 || c == 0 || c == cols - 1) {
                long long neighborhood = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    int rr_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        neighborhood += (long long)matrix[rr_base + cc];
                    }
                }

                int idx = row_base + c;
                if (channel[idx]) {
                    left_total += neighborhood;
                } else {
                    right_total += neighborhood;
                }
            }
        }
    }

    if (rows > 2 && cols > 2) {
        int interior_cols = cols - 2;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_cols);

        vint64m2_t vleft_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vright_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            const int *row_up = matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols;
            const int *row_mid = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
            const int *row_dn = matrix + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols;
            const unsigned char *chan_row = channel + (ptrdiff_t)r * (ptrdiff_t)cols;

            int c = 1;
            int remaining = interior_cols;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up + (c - 1), vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1(row_up + c, vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + (c + 1), vl);

                vint32m1_t mid_l = __riscv_vle32_v_i32m1(row_mid + (c - 1), vl);
                vint32m1_t mid_m = __riscv_vle32_v_i32m1(row_mid + c, vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1(row_mid + (c + 1), vl);

                vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn + (c - 1), vl);
                vint32m1_t dn_m = __riscv_vle32_v_i32m1(row_dn + c, vl);
                vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn + (c + 1), vl);

                vint64m2_t sum64 = __riscv_vsext_vf2_i64m2(up_l, vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(up_m, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(up_r, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(mid_l, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(mid_m, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(mid_r, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(dn_l, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(dn_m, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(dn_r, vl), vl);

                vuint8mf4_t ch8 = __riscv_vle8_v_u8mf4((const uint8_t *)(chan_row + c), vl);
                vuint32m1_t ch32u = __riscv_vzext_vf4_u32m1(ch8, vl);
                vint32m1_t ch32 = __riscv_vreinterpret_v_u32m1_i32m1(ch32u);
                vbool32_t mleft = __riscv_vmsne_vx_i32m1_b32(ch32, 0, vl);
                vbool32_t mright = __riscv_vmseq_vx_i32m1_b32(ch32, 0, vl);

                vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t left_contrib = __riscv_vmerge_vvm_i64m2(vzero64, sum64, mleft, vl);
                vint64m2_t right_contrib = __riscv_vmerge_vvm_i64m2(vzero64, sum64, mright, vl);

                vleft_acc = __riscv_vadd_vv_i64m2_tu(vleft_acc, vleft_acc, left_contrib, vl);
                vright_acc = __riscv_vadd_vv_i64m2_tu(vright_acc, vright_acc, right_contrib, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        long long left_vec = (long long)__riscv_vmv_x_s_i64m1_i64(
            __riscv_vredsum_vs_i64m2_i64m1(vleft_acc, vzero1, vlmax));
        long long right_vec = (long long)__riscv_vmv_x_s_i64m1_i64(
            __riscv_vredsum_vs_i64m2_i64m1(vright_acc, vzero1, vlmax));

        left_total += left_vec;
        right_total += right_vec;
    }

    if (sum_left) {
        *sum_left = left_total;
    }
    if (sum_right) {
        *sum_right = right_total;
    }

    return 1;
}
