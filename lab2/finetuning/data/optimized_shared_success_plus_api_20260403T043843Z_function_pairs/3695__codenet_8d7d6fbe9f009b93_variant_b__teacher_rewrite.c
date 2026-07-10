/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3695
 * Dataset record id: teacher::codenet_8d7d6fbe9f009b93_variant_b::grounded_direct_v1
 * sample_id: codenet_8d7d6fbe9f009b93_variant_b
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
void neighborhood_floor_sqrt_sum(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long sum = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int x = src[rr * cols + cc];
                        if (x < 0) {
                            x = 0;
                        }

                        int low = 0;
                        int high = x;
                        int root = 0;

                        while (low <= high) {
                            int mid = low + (high - low) / 2;
                            long long sq = (long long)mid * (long long)mid;

                            if (sq <= (long long)x) {
                                root = mid;
                                low = mid + 1;
                            } else {
                                high = mid - 1;
                            }
                        }

                        sum += (long long)root;
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * cols + c] = (int)sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_floor_sqrt_sum(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; r++) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; c++) {
                long long sum = 0;
                for (int rr = r - 1; rr <= r + 1; rr++) {
                    for (int cc = c - 1; cc <= c + 1; cc++) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            int x = src[rr * cols + cc];
                            if (x < 0) {
                                x = 0;
                            }
                            int low = 0;
                            int high = x;
                            int root = 0;
                            while (low <= high) {
                                int mid = low + (high - low) / 2;
                                long long sq = (long long)mid * (long long)mid;
                                if (sq <= (long long)x) {
                                    root = mid;
                                    low = mid + 1;
                                } else {
                                    high = mid - 1;
                                }
                            }
                            sum += (long long)root;
                        }
                    }
                }
                dst[r * cols + c] = (int)sum;
            }
            continue;
        }

        {
            int c = 0;
            long long sum = 0;
            for (int rr = r - 1; rr <= r + 1; rr++) {
                for (int cc = c - 1; cc <= c + 1; cc++) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int x = src[rr * cols + cc];
                        if (x < 0) {
                            x = 0;
                        }
                        int low = 0;
                        int high = x;
                        int root = 0;
                        while (low <= high) {
                            int mid = low + (high - low) / 2;
                            long long sq = (long long)mid * (long long)mid;
                            if (sq <= (long long)x) {
                                root = mid;
                                low = mid + 1;
                            } else {
                                high = mid - 1;
                            }
                        }
                        sum += (long long)root;
                    }
                }
            }
            dst[r * cols + c] = (int)sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; dr++) {
                const int32_t *row_base = (const int32_t *)src + (r + dr) * cols + (c - 1);
                for (int k = 0; k < 3; k++) {
                    vint32m1_t vx = __riscv_vle32_v_i32m1(row_base + k, vl);
                    vx = __riscv_vmax_vx_i32m1(vx, 0, vl);

                    vfloat32m1_t vxf = __riscv_vfcvt_f_x_v_f32m1(vx, vl);
                    vfloat32m1_t vsq = __riscv_vfsqrt_v_f32m1(vxf, vl);
                    vint32m1_t vy = __riscv_vfcvt_x_f_v_i32m1(vsq, vl);

                    vint64m2_t x64 = __riscv_vsext_vf2_i64m2(vx, vl);
                    vint64m2_t y2 = __riscv_vwmul_vv_i64m2(vy, vy, vl);
                    vbool32_t m_dec = __riscv_vmsgt_vv_i64m2_b32(y2, x64, vl);
                    vy = __riscv_vsub_vx_i32m1_m(m_dec, vy, 1, vl);

                    vint32m1_t vy1 = __riscv_vadd_vx_i32m1(vy, 1, vl);
                    vint64m2_t y1_2 = __riscv_vwmul_vv_i64m2(vy1, vy1, vl);
                    vbool32_t m_inc = __riscv_vmsle_vv_i64m2_b32(y1_2, x64, vl);
                    vy = __riscv_vadd_vx_i32m1_m(m_inc, vy, 1, vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, vy, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)dst + r * cols + c, vacc, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            long long sum = 0;
            for (int rr = r - 1; rr <= r + 1; rr++) {
                for (int cc = c_last - 1; cc <= c_last + 1; cc++) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int x = src[rr * cols + cc];
                        if (x < 0) {
                            x = 0;
                        }
                        int low = 0;
                        int high = x;
                        int root = 0;
                        while (low <= high) {
                            int mid = low + (high - low) / 2;
                            long long sq = (long long)mid * (long long)mid;
                            if (sq <= (long long)x) {
                                root = mid;
                                low = mid + 1;
                            } else {
                                high = mid - 1;
                            }
                        }
                        sum += (long long)root;
                    }
                }
            }
            dst[r * cols + c_last] = (int)sum;
        }
    }
}
