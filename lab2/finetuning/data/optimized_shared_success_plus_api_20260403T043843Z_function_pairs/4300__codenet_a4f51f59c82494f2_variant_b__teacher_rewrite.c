/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4300
 * Dataset record id: teacher::codenet_a4f51f59c82494f2_variant_b::grounded_direct_v1
 * sample_id: codenet_a4f51f59c82494f2_variant_b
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
int compute_log_neighborhood_map(const int *src, int rows, int cols, int src_stride, int base, int *dst, int dst_stride) {
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols || base <= 1) {
        return -1;
    }

    int r = 1;
    int written = 0;

    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            long long acc = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    acc += (long long)src[rr * src_stride + cc];
                    cc++;
                }
                rr++;
            }

            if (acc < 0) {
                acc = -acc;
            }

            int level = 0;
            while (acc > 0) {
                acc /= base;
                level++;
            }

            dst[r * dst_stride + c] = level;
            written++;
            c++;
        }
        r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_log_neighborhood_map(const int *src, int rows, int cols, int src_stride, int base, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols || base <= 1) {
        return -1;
    }

    int written = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = src + (size_t)(r - 1) * (size_t)src_stride;
        const int *row1 = src + (size_t)r * (size_t)src_stride;
        const int *row2 = src + (size_t)(r + 1) * (size_t)src_stride;
        int *drow = dst + (size_t)r * (size_t)dst_stride;

        for (int c = 1; c < cols - 1;) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint64m2_t acc = __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + c - 1, vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + c, vl), vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + c + 1, vl), vl), vl);

            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row1 + c - 1, vl), vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row1 + c, vl), vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row1 + c + 1, vl), vl), vl);

            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row2 + c - 1, vl), vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row2 + c, vl), vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row2 + c + 1, vl), vl), vl);

            vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(acc, 0, vl);
            vint64m2_t nacc = __riscv_vneg_v_i64m2(acc, vl);
            acc = __riscv_vmerge_vvm_i64m2(acc, nacc, neg, vl);

            vint32m1_t level = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m = __riscv_vmsne_vx_i64m2_b32(acc, 0, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                acc = __riscv_vdiv_vx_i64m2_m(m, acc, (int64_t)base, vl);
                level = __riscv_vadd_vx_i32m1_m(m, level, 1, vl);
                m = __riscv_vmsne_vx_i64m2_b32(acc, 0, vl);
            }

            __riscv_vse32_v_i32m1(drow + c, level, vl);
            written += (int)vl;
            c += (int)vl;
        }
    }

    return written;
}
