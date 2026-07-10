/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2386
 * Dataset record id: teacher::codenet_568c3973bd63cbab_variant_b::grounded_direct_v1
 * sample_id: codenet_568c3973bd63cbab_variant_b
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
void sieve_guided_neighborhood_accumulate(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, unsigned char *column_prime) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        column_prime[c] = 1;
    }
    column_prime[0] = 0;
    if (cols > 1) {
        column_prime[1] = 0;
    }

    for (int i = 2; i < cols; ++i) {
        if (column_prime[i]) {
            for (int j = i + i; j < cols; j += i) {
                column_prime[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int br_end = br + 4;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 8) {
            int bc_end = bc + 8;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                for (int c = bc; c < bc_end; ++c) {
                    if (!column_prime[c]) {
                        dst[r * dst_stride + c] = src[r * src_stride + c];
                        continue;
                    }

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * src_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                        }
                    }

                    dst[r * dst_stride + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_guided_neighborhood_accumulate(const int *src, int rows, int cols,
                                         int src_stride, int *dst,
                                         int dst_stride,
                                         unsigned char *column_prime)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        column_prime[c] = 1;
    }
    column_prime[0] = 0;
    if (cols > 1) {
        column_prime[1] = 0;
    }

    for (int i = 2; i < cols; ++i) {
        if (column_prime[i]) {
            for (int j = i + i; j < cols; j += i) {
                column_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        const int *row0 = src + r0 * src_stride;
        const int *row1 = src + r * src_stride;
        const int *row2 = src + r1 * src_stride;
        int *dst_row = dst + r * dst_stride;

        if (cols == 1) {
            if (!column_prime[0]) {
                dst_row[0] = row1[0];
            } else {
                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    sum += src[rr * src_stride];
                }
                dst_row[0] = sum;
            }
            continue;
        }

        if (!column_prime[0]) {
            dst_row[0] = row1[0];
        } else {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *rp = src + rr * src_stride;
                sum += rp[0];
                sum += rp[1];
            }
            dst_row[0] = sum;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_end - c));

            vuint8m1_t vprime = __riscv_vle8_v_u8m1((const uint8_t *)(column_prime + c), vl);
            vbool8_t mprime = __riscv_vmsne_vx_u8m1_b8(vprime, 0, vl);

            vint32m4_t vsrc = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c), vl);

            vint32m4_t a0 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c - 1), vl);
            vint32m4_t a1 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c), vl);
            vint32m4_t a2 = __riscv_vle32_v_i32m4((const int32_t *)(row0 + c + 1), vl);
            vint32m4_t sum0 = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(a0, a1, vl), a2, vl);

            vint32m4_t b0 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c - 1), vl);
            vint32m4_t b2 = __riscv_vle32_v_i32m4((const int32_t *)(row1 + c + 1), vl);
            vint32m4_t sum1 = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(b0, vsrc, vl), b2, vl);

            vint32m4_t d0 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c - 1), vl);
            vint32m4_t d1 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c), vl);
            vint32m4_t d2 = __riscv_vle32_v_i32m4((const int32_t *)(row2 + c + 1), vl);
            vint32m4_t sum2 = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(d0, d1, vl), d2, vl);

            vint32m4_t vsum;
            if (r0 == r1) {
                vsum = sum1;
            } else if (r0 == r) {
                vsum = __riscv_vadd_vv_i32m4(sum1, sum2, vl);
            } else if (r1 == r) {
                vsum = __riscv_vadd_vv_i32m4(sum0, sum1, vl);
            } else {
                vsum = __riscv_vadd_vv_i32m4(__riscv_vadd_vv_i32m4(sum0, sum1, vl), sum2, vl);
            }

            vint32m4_t vout = __riscv_vmerge_vvm_i32m4(vsrc, vsum, mprime, vl);
            __riscv_vse32_v_i32m4((int32_t *)(dst_row + c), vout, vl);

            c += (int)vl;
        }

        int last = cols - 1;
        if (!column_prime[last]) {
            dst_row[last] = row1[last];
        } else {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *rp = src + rr * src_stride;
                sum += rp[last - 1];
                sum += rp[last];
            }
            dst_row[last] = sum;
        }
    }
}
