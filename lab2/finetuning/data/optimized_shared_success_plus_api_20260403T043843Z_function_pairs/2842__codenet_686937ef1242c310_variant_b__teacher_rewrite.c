/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2842
 * Dataset record id: teacher::codenet_686937ef1242c310_variant_b::grounded_direct_v1
 * sample_id: codenet_686937ef1242c310_variant_b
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
void neighborhood_lowbit_popcount10(const unsigned int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const unsigned int *src_row = src + rr * src_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    unsigned int n = *(src_row + cc);
                    int cnt = 0;
                    for (int i = 0; i < 10; ++i) {
                        if (n & (1u << i)) {
                            ++cnt;
                        }
                    }
                    sum += cnt;
                }
            }

            *(dst + r * dst_stride + c) = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_lowbit_popcount10(const unsigned int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int32_t prev_buf[cols];
    int32_t cur_buf[cols];
    int32_t next_buf[cols];
    int32_t *prev = prev_buf;
    int32_t *cur = cur_buf;
    int32_t *next = next_buf;

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev + c, vz, vl);
        c += (int)vl;
    }

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vuint32m1_t x = __riscv_vle32_v_u32m1((const uint32_t *)(src + c), vl);
        x = __riscv_vand_vx_u32m1(x, 1023u, vl);
        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 2, vl);
        t = __riscv_vand_vx_u32m1(t, 0x33333333u, vl);
        x = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);
        x = __riscv_vmul_vx_u32m1(x, 0x01010101u, vl);
        x = __riscv_vsrl_vx_u32m1(x, 24, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(cur + c), x, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        const unsigned int *row1 = src + src_stride;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint32m1_t x = __riscv_vle32_v_u32m1((const uint32_t *)(row1 + c), vl);
            x = __riscv_vand_vx_u32m1(x, 1023u, vl);
            vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            x = __riscv_vsub_vv_u32m1(x, t, vl);
            t = __riscv_vsrl_vx_u32m1(x, 2, vl);
            t = __riscv_vand_vx_u32m1(t, 0x33333333u, vl);
            x = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            t = __riscv_vsrl_vx_u32m1(x, 4, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);
            x = __riscv_vmul_vx_u32m1(x, 0x01010101u, vl);
            x = __riscv_vsrl_vx_u32m1(x, 24, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(next + c), x, vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(next + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int32_t *dst_row = (int32_t *)(dst + r * dst_stride);

        if (cols == 1) {
            dst_row[0] = prev[0] + cur[0] + next[0];
        } else {
            dst_row[0] = (prev[0] + prev[1]) + (cur[0] + cur[1]) + (next[0] + next[1]);

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + c - 1, vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + c, vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + c + 1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p2, vl);

                vint32m1_t q0 = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t q1 = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t q2 = __riscv_vle32_v_i32m1(cur + c + 1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q2, vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1(next + c - 1, vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(next + c, vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(next + c + 1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n2, vl);

                __riscv_vse32_v_i32m1(dst_row + c, sumv, vl);
                c += (int)vl;
            }

            dst_row[cols - 1] = (prev[cols - 2] + prev[cols - 1]) +
                                (cur[cols - 2] + cur[cols - 1]) +
                                (next[cols - 2] + next[cols - 1]);
        }

        int32_t *old_prev = prev;
        prev = cur;
        cur = next;
        next = old_prev;

        int load_row = r + 2;
        if (load_row < rows) {
            const unsigned int *src_row = src + load_row * src_stride;
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vuint32m1_t x = __riscv_vle32_v_u32m1((const uint32_t *)(src_row + c), vl);
                x = __riscv_vand_vx_u32m1(x, 1023u, vl);
                vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
                t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
                x = __riscv_vsub_vv_u32m1(x, t, vl);
                t = __riscv_vsrl_vx_u32m1(x, 2, vl);
                t = __riscv_vand_vx_u32m1(t, 0x33333333u, vl);
                x = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
                x = __riscv_vadd_vv_u32m1(x, t, vl);
                t = __riscv_vsrl_vx_u32m1(x, 4, vl);
                x = __riscv_vadd_vv_u32m1(x, t, vl);
                x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);
                x = __riscv_vmul_vx_u32m1(x, 0x01010101u, vl);
                x = __riscv_vsrl_vx_u32m1(x, 24, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(next + c), x, vl);
                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(next + c, vz, vl);
                c += (int)vl;
            }
        }
    }
}
