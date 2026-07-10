/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1867
 * Dataset record id: teacher::codenet_42cd1917791dd754_variant_b::grounded_direct_v1
 * sample_id: codenet_42cd1917791dd754_variant_b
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
unsigned int matrix_neighborhood_fingerprint(const int *matrix, int rows, int cols, int stride,
                                             unsigned int *fingerprints, int fp_stride)
{
    if (rows < 3 || cols < 3 || stride < cols || fp_stride < cols - 2) {
        return 0u;
    }

    unsigned int global = 0u;
    for (int r = 1; r < rows - 1; ++r) {
        unsigned int row_hash = 0u;
        for (int c = 1; c < cols - 1; ++c) {
            long long acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * stride + (c - 1);
                acc += (long long)matrix[base];
                acc += 2LL * matrix[base + 1];
                acc += (long long)matrix[base + 2];
            }
            unsigned int sample = (unsigned int)(acc ^ (long long)(r * 131 + c * 197));
            row_hash = sample + (row_hash << 6) + (row_hash << 16) - row_hash;
            fingerprints[(r - 1) * fp_stride + (c - 1)] = row_hash;
        }
        global = row_hash + (global << 6) + (global << 16) - global;
    }

    return global;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int matrix_neighborhood_fingerprint(const int *matrix, int rows, int cols, int stride, unsigned int *fingerprints,
                                             int fp_stride)
{
    if (rows < 3 || cols < 3 || stride < cols || fp_stride < cols - 2) {
        return 0u;
    }

    const unsigned int kMul = 65599u;
    const int inner_cols = cols - 2;
    unsigned int global = 0u;

    for (int r = 1; r < rows - 1; ++r) {
        unsigned int row_hash = 0u;
        unsigned int *out_row = fingerprints + (r - 1) * fp_stride;
        const unsigned int r131 = (unsigned int)(r * 131);

        for (int i = 0; i < inner_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - i));

            const int *row_m1 = matrix + (r - 1) * stride + i;
            const int *row_0 = matrix + r * stride + i;
            const int *row_p1 = matrix + (r + 1) * stride + i;

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + 0, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + 0, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + 0, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + 2, vl);

            vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t t;

            t = __riscv_vsext_vf2_i64m2(v00, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v01, vl);
            t = __riscv_vsll_vx_i64m2(t, 1, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v02, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);

            t = __riscv_vsext_vf2_i64m2(v10, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v11, vl);
            t = __riscv_vsll_vx_i64m2(t, 1, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v12, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);

            t = __riscv_vsext_vf2_i64m2(v20, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v21, vl);
            t = __riscv_vsll_vx_i64m2(t, 1, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);
            t = __riscv_vsext_vf2_i64m2(v22, vl);
            acc = __riscv_vadd_vv_i64m2(acc, t, vl);

            vuint64m2_t acc_u = __riscv_vreinterpret_v_i64m2_u64m2(acc);
            vuint32m1_t acc32 = __riscv_vnsrl_wx_u32m1(acc_u, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vc = __riscv_vadd_vx_u32m1(vid, (unsigned int)(i + 1), vl);
            vuint32m1_t mix = __riscv_vmul_vx_u32m1(vc, 197u, vl);
            mix = __riscv_vadd_vx_u32m1(mix, r131, vl);

            vuint32m1_t sample = __riscv_vxor_vv_u32m1(acc32, mix, vl);

            vuint32m1_t a = __riscv_vmv_v_x_u32m1(kMul, vl);
            vuint32m1_t b = sample;

            for (size_t off = 1; off < vl; off <<= 1) {
                vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(vid, (unsigned int)off, vl);
                vuint32m1_t idx2 = __riscv_vsub_vx_u32m1(vid, (unsigned int)off, vl);
                vuint32m1_t a_prev = __riscv_vrgather_vv_u32m1(a, idx2, vl);
                vuint32m1_t b_prev = __riscv_vrgather_vv_u32m1(b, idx2, vl);

                vuint32m1_t a_new = __riscv_vmul_vv_u32m1(a, a_prev, vl);
                vuint32m1_t b_new = __riscv_vadd_vv_u32m1(__riscv_vmul_vv_u32m1(a, b_prev, vl), b, vl);

                a = __riscv_vmerge_vvm_u32m1(a, a_new, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, b_new, m, vl);
            }

            vuint32m1_t out = __riscv_vadd_vv_u32m1(b, __riscv_vmul_vx_u32m1(a, row_hash, vl), vl);
            __riscv_vse32_v_u32m1(out_row + i, out, vl);

            vuint32m1_t last = __riscv_vslidedown_vx_u32m1(out, (size_t)(vl - 1), vl);
            row_hash = __riscv_vmv_x_s_u32m1_u32(last);
            i += (int)vl;
        }

        global = row_hash + global * kMul;
    }

    return global;
}
