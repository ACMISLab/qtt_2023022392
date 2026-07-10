/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4647
 * Dataset record id: teacher::codenet_b3be142489ed2505_variant_b::grounded_direct_v1
 * sample_id: codenet_b3be142489ed2505_variant_b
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
void neighborhood_power_accumulate(int rows, int cols, const int src[rows][cols], long long dst[rows][cols], int exp) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            long long sum = 0;
            int r = r0;
            while (r <= r1) {
                int c = c0;
                while (c <= c1) {
                    long long p = 1;
                    int e = exp;
                    int base = src[r][c];
                    while (e > 0) {
                        p *= base;
                        --e;
                    }
                    sum += p;
                    ++c;
                }
                ++r;
            }

            dst[i][j] = sum;
            ++j;
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_power_accumulate(int rows, int cols, const int src[rows][cols], long long dst[rows][cols], int exp)
{
    int safe_cols = (cols > 0) ? cols : 1;
    long long pow0[safe_cols];
    long long pow1[safe_cols];
    long long pow2[safe_cols];

    int i = 0;
    while (i < rows) {
        if (cols <= 0) {
            ++i;
            continue;
        }

        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < rows) ? (i + 1) : i;
        int row_count = r1 - r0 + 1;

        long long *pow_rows[3];
        pow_rows[0] = pow0;
        pow_rows[1] = pow1;
        pow_rows[2] = pow2;

        int rr = 0;
        if (exp <= 0) {
            while (rr < row_count) {
                long long *prow = pow_rows[rr];
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                    vint64m1_t vone = __riscv_vmv_v_x_i64m1(1, vl);
                    __riscv_vse64_v_i64m1((int64_t *)&prow[c], vone, vl);
                    c += (int)vl;
                }
                ++rr;
            }
        } else {
            unsigned int exp_u = (unsigned int)exp;
            while (rr < row_count) {
                int r = r0 + rr;
                const int32_t *src_row = (const int32_t *)&src[r][0];
                long long *prow = pow_rows[rr];

                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));

                    vint32mf2_t vbase32 = __riscv_vle32_v_i32mf2(src_row + c, vl);
                    vint64m1_t vbase = __riscv_vsext_vf2_i64m1(vbase32, vl);

                    vint64m1_t vterm;
                    if (exp_u == 1u) {
                        vterm = vbase;
                    } else {
                        vterm = __riscv_vmv_v_x_i64m1(1, vl);
                        vint64m1_t vpow = vbase;
                        unsigned int e = exp_u;
                        while (e) {
                            if (e & 1u) {
                                vterm = __riscv_vmul_vv_i64m1(vterm, vpow, vl);
                            }
                            e >>= 1;
                            if (e) {
                                vpow = __riscv_vmul_vv_i64m1(vpow, vpow, vl);
                            }
                        }
                    }

                    __riscv_vse64_v_i64m1((int64_t *)&prow[c], vterm, vl);
                    c += (int)vl;
                }
                ++rr;
            }
        }

        if (cols == 1) {
            long long sum = 0;
            rr = 0;
            while (rr < row_count) {
                sum += pow_rows[rr][0];
                ++rr;
            }
            dst[i][0] = sum;
            ++i;
            continue;
        }

        long long left_sum = 0;
        rr = 0;
        while (rr < row_count) {
            left_sum += pow_rows[rr][0] + pow_rows[rr][1];
            ++rr;
        }
        dst[i][0] = left_sum;

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - j));
            vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

            rr = 0;
            while (rr < row_count) {
                const long long *pr = pow_rows[rr];
                vint64m1_t vleft = __riscv_vle64_v_i64m1((const int64_t *)&pr[j - 1], vl);
                vint64m1_t vmid = __riscv_vle64_v_i64m1((const int64_t *)&pr[j], vl);
                vint64m1_t vright = __riscv_vle64_v_i64m1((const int64_t *)&pr[j + 1], vl);

                vsum = __riscv_vadd_vv_i64m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, vmid, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, vright, vl);
                ++rr;
            }

            __riscv_vse64_v_i64m1((int64_t *)&dst[i][j], vsum, vl);
            j += (int)vl;
        }

        long long right_sum = 0;
        rr = 0;
        while (rr < row_count) {
            right_sum += pow_rows[rr][cols - 2] + pow_rows[rr][cols - 1];
            ++rr;
        }
        dst[i][cols - 1] = right_sum;

        ++i;
    }
}
