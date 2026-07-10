/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0512
 * Dataset record id: teacher::codenet_0fd8331804be2336_variant_b::grounded_direct_v1
 * sample_id: codenet_0fd8331804be2336_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int matrix_neighbor_digitlen_sum(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int r = 0;
    int total = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int rr = r - 1;
            int cell_sum = 0;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        long long v = src[rr * src_stride + cc];
                        if (v < 0) {
                            v = -v;
                        }

                        int len = 1;
                        while (v >= 10) {
                            v /= 10;
                            ++len;
                        }
                        cell_sum += len;
                    }
                    ++cc;
                }
                ++rr;
            }

            dst[r * dst_stride + c] = cell_sum;
            total += cell_sum;
            ++c;
        }
        ++r;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_digitlen_sum(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int prev_buf[cols];
    int cur_buf[cols];
    int next_buf[cols];
    int *prev_row = prev_buf;
    int *cur_row = cur_buf;
    int *next_row = next_buf;

    for (int c = 0; c < cols; ++c) {
        prev_row[c] = 0;
    }

    const int *src_row0 = src;
    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(src_row0 + c), vl);
        vint64m2_t x64 = __riscv_vsext_vf2_i64m2(x, vl);
        vint64m2_t sign64 = __riscv_vsra_vx_i64m2(x64, 63, vl);
        vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(x64, sign64, vl), sign64, vl);

        vint32m1_t len = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 10LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 100LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
        m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000000LL, vl);
        len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);

        __riscv_vse32_v_i32m1((int32_t *)(cur_row + c), len, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        const int *src_row1 = src + src_stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(src_row1 + c), vl);
            vint64m2_t x64 = __riscv_vsext_vf2_i64m2(x, vl);
            vint64m2_t sign64 = __riscv_vsra_vx_i64m2(x64, 63, vl);
            vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(x64, sign64, vl), sign64, vl);

            vint32m1_t len = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 10LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 100LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
            m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000000LL, vl);
            len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(next_row + c), len, vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_row[c] = 0;
        }
    }

    int total = 0;

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * dst_stride;

        if (cols == 1) {
            int cell = prev_row[0] + cur_row[0] + next_row[0];
            dst_row[0] = cell;
            total += cell;
        } else {
            int left = prev_row[0] + cur_row[0] + next_row[0]
                     + prev_row[1] + cur_row[1] + next_row[1];
            dst_row[0] = left;
            total += left;

            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t t;

                t = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c - 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c + 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                t = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c - 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c + 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                t = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c - 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                t = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c + 1), vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), acc, vl);

                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(acc, zero, vl);
                int chunk = 0;
                __riscv_vse32_v_i32m1((int32_t *)&chunk, sumv, 1);
                total += chunk;

                c += (int)vl;
                remaining -= (int)vl;
            }

            int right_idx = cols - 1;
            int right = prev_row[right_idx] + cur_row[right_idx] + next_row[right_idx]
                      + prev_row[right_idx - 1] + cur_row[right_idx - 1] + next_row[right_idx - 1];
            dst_row[right_idx] = right;
            total += right;
        }

        int *tmp = prev_row;
        prev_row = cur_row;
        cur_row = next_row;
        next_row = tmp;

        int next_src_r = r + 2;
        if (next_src_r < rows) {
            const int *src_next = src + next_src_r * src_stride;
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(src_next + c), vl);
                vint64m2_t x64 = __riscv_vsext_vf2_i64m2(x, vl);
                vint64m2_t sign64 = __riscv_vsra_vx_i64m2(x64, 63, vl);
                vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(x64, sign64, vl), sign64, vl);

                vint32m1_t len = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 10LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 100LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 10000000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 100000000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);
                m = __riscv_vmsge_vx_i64m2_b32(abs64, 1000000000LL, vl);
                len = __riscv_vadd_vx_i32m1_m(m, len, 1, vl);

                __riscv_vse32_v_i32m1((int32_t *)(next_row + c), len, vl);
                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                next_row[c] = 0;
            }
        }
    }

    return total;
}
