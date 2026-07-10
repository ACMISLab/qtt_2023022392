/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4212
 * Dataset record id: teacher::codenet_a18c987e80fcc76c_variant_b::grounded_direct_v1
 * sample_id: codenet_a18c987e80fcc76c_variant_b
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
void settle_columns_and_compute_block_density(const int *src, int rows, int cols, int *settled, int *block_density)
{
    int r, c;
    if (!src || !settled || !block_density || rows <= 0 || cols <= 0) {
        return;
    }

    for (c = 0; c < cols; ++c) {
        int count = 0;
        for (r = 0; r < rows; ++r) {
            int idx = r * cols + c;
            if (src[idx] > 0) {
                ++count;
            }
            settled[idx] = 0;
        }

        r = rows - count;
        if (r < 0) {
            r = 0;
        }
        for (; r < rows; ++r) {
            settled[r * cols + c] = 1;
        }
    }

    for (r = 0; r < rows; r += 2) {
        int r_end = (r + 2 < rows) ? (r + 2) : rows;
        for (c = 0; c < cols; c += 2) {
            int c_end = (c + 2 < cols) ? (c + 2) : cols;
            int rr, cc;
            int sum = 0;

            for (rr = r; rr < r_end; ++rr) {
                int base = rr * cols;
                for (cc = c; cc < c_end; ++cc) {
                    sum += settled[base + cc];
                }
            }

            for (rr = r; rr < r_end; ++rr) {
                int base = rr * cols;
                for (cc = c; cc < c_end; ++cc) {
                    block_density[base + cc] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_columns_and_compute_block_density(const int *src, int rows, int cols, int *settled, int *block_density)
{
    if (!src || !settled || !block_density || rows <= 0 || cols <= 0) {
        return;
    }

    {
        size_t total = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - i);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(settled + i), vzero, vl);
            i += vl;
        }
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
    for (int c = 0; c < cols; ++c) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int r = 0; r < rows;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
            const int32_t *srcp = (const int32_t *)(src + (size_t)r * (size_t)cols + (size_t)c);
            vint32m1_t v = __riscv_vlse32_v_i32m1(srcp, stride_bytes, vl);

            vbool32_t mle0 = __riscv_vmslt_vx_i32m1_b32(v, 1, vl);
            vbool32_t mpos = __riscv_vmnot_m_b32(mle0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t v01 = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vone, mpos, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, v01, vl);

            r += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, z, vlmax);
        int count = __riscv_vmv_x_s_i32m1_i32(red);

        int r0 = rows - count;
        if (r0 < 0) r0 = 0;
        for (int r = r0; r < rows;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
            int32_t *dstp = (int32_t *)(settled + (size_t)r * (size_t)cols + (size_t)c);
            __riscv_vsse32_v_i32m1(dstp, stride_bytes, __riscv_vmv_v_x_i32m1(1, vl), vl);
            r += (int)vl;
        }
    }

    int pairs = cols >> 1;
    int rem = cols & 1;
    for (int r = 0; r < rows; r += 2) {
        int r1 = r + 1;
        int have_r1 = (r1 < rows);
        int cpair = 0;
        while (cpair < pairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - cpair));
            const int32_t *s0 = (const int32_t *)(settled + (size_t)r * (size_t)cols + (size_t)(2 * cpair));
            vint32m1x2_t seg0 = __riscv_vlseg2e32_v_i32m1x2(s0, vl);
            vint32m1_t sum0 = __riscv_vadd_vv_i32m1(seg0.__val[0], seg0.__val[1], vl);

            vint32m1_t block = sum0;
            if (have_r1) {
                const int32_t *s1 = (const int32_t *)(settled + (size_t)r1 * (size_t)cols + (size_t)(2 * cpair));
                vint32m1x2_t seg1 = __riscv_vlseg2e32_v_i32m1x2(s1, vl);
                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(seg1.__val[0], seg1.__val[1], vl);
                block = __riscv_vadd_vv_i32m1(block, sum1, vl);
            }

            vint32m1x2_t out;
            out.__val[0] = block;
            out.__val[1] = block;
            int32_t *d0 = (int32_t *)(block_density + (size_t)r * (size_t)cols + (size_t)(2 * cpair));
            __riscv_vsseg2e32_v_i32m1x2(d0, out, vl);
            if (have_r1) {
                int32_t *d1 = (int32_t *)(block_density + (size_t)r1 * (size_t)cols + (size_t)(2 * cpair));
                __riscv_vsseg2e32_v_i32m1x2(d1, out, vl);
            }
            cpair += (int)vl;
        }

        if (rem) {
            int c = cols - 1;
            int sum = settled[r * cols + c];
            if (have_r1) sum += settled[r1 * cols + c];
            block_density[r * cols + c] = sum;
            if (have_r1) block_density[r1 * cols + c] = sum;
        }
    }
}
