/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3615
 * Dataset record id: teacher::codenet_8ac15713ed877486_variant_b::grounded_direct_v1
 * sample_id: codenet_8ac15713ed877486_variant_b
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
long long accumulate_2x2_block_gcd(const int *matrix, int rows, int cols, int stride, long long *block_gcd, int block_stride) {
    if (matrix == 0 || block_gcd == 0 || rows < 2 || cols < 2 || stride < cols || block_stride < (cols - 1)) {
        return 0;
    }

    long long total = 0;
    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            long long g = 0;
            for (int dr = 0; dr < 2; ++dr) {
                for (int dc = 0; dc < 2; ++dc) {
                    long long v = (long long)matrix[(r + dr) * stride + (c + dc)];
                    if (v < 0) {
                        v = -v;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        long long a = g;
                        long long b = v;
                        while (b != 0) {
                            long long t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            block_gcd[r * block_stride + c] = g;
            total += g;
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_2x2_block_gcd(const int *matrix, int rows, int cols, int stride, long long *block_gcd, int block_stride)
{
    if (matrix == 0 || block_gcd == 0 || rows < 2 || cols < 2 || stride < cols || block_stride < (cols - 1)) {
        return 0;
    }

    const int out_cols = cols - 1;
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vtotal = vzero;

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + (ptrdiff_t)r * stride;
        const int *row1 = matrix + (ptrdiff_t)(r + 1) * stride;
        long long *out_row = block_gcd + (ptrdiff_t)r * block_stride;

        for (int c = 0; c < out_cols; c += (int)vlmax) {
            const size_t rem = (size_t)(out_cols - c);
            const vbool64_t mask = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vlmax);

            vint32mf2_t v00_32 = __riscv_vle32_v_i32mf2_m(mask, (const int32_t *)(row0 + c), vlmax);
            vint32mf2_t v01_32 = __riscv_vle32_v_i32mf2_m(mask, (const int32_t *)(row0 + c + 1), vlmax);
            vint32mf2_t v10_32 = __riscv_vle32_v_i32mf2_m(mask, (const int32_t *)(row1 + c), vlmax);
            vint32mf2_t v11_32 = __riscv_vle32_v_i32mf2_m(mask, (const int32_t *)(row1 + c + 1), vlmax);

            vint64m1_t v00 = __riscv_vsext_vf2_i64m1(v00_32, vlmax);
            vint64m1_t v01 = __riscv_vsext_vf2_i64m1(v01_32, vlmax);
            vint64m1_t v10 = __riscv_vsext_vf2_i64m1(v10_32, vlmax);
            vint64m1_t v11 = __riscv_vsext_vf2_i64m1(v11_32, vlmax);

            vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(v00, 0, vlmax);
            vint64m1_t vabs = __riscv_vmerge_vvm_i64m1(v00, __riscv_vneg_v_i64m1(v00, vlmax), mneg, vlmax);
            v00 = __riscv_vmerge_vvm_i64m1(vzero, vabs, mask, vlmax);

            mneg = __riscv_vmslt_vx_i64m1_b64(v01, 0, vlmax);
            vabs = __riscv_vmerge_vvm_i64m1(v01, __riscv_vneg_v_i64m1(v01, vlmax), mneg, vlmax);
            v01 = __riscv_vmerge_vvm_i64m1(vzero, vabs, mask, vlmax);

            mneg = __riscv_vmslt_vx_i64m1_b64(v10, 0, vlmax);
            vabs = __riscv_vmerge_vvm_i64m1(v10, __riscv_vneg_v_i64m1(v10, vlmax), mneg, vlmax);
            v10 = __riscv_vmerge_vvm_i64m1(vzero, vabs, mask, vlmax);

            mneg = __riscv_vmslt_vx_i64m1_b64(v11, 0, vlmax);
            vabs = __riscv_vmerge_vvm_i64m1(v11, __riscv_vneg_v_i64m1(v11, vlmax), mneg, vlmax);
            v11 = __riscv_vmerge_vvm_i64m1(vzero, vabs, mask, vlmax);

            /* g01 = gcd(v00, v01) */
            vint64m1_t a = v00;
            vint64m1_t b = v01;
            for (;;) {
                vbool64_t m = __riscv_vmsne_vx_i64m1_b64(b, 0, vlmax);
                if (__riscv_vcpop_m_b64(m, vlmax) == 0) {
                    break;
                }
                vint64m1_t r = __riscv_vrem_vv_i64m1_m(m, a, b, vlmax);
                a = __riscv_vmerge_vvm_i64m1(a, b, m, vlmax);
                b = __riscv_vmerge_vvm_i64m1(b, r, m, vlmax);
            }
            vint64m1_t g01 = a;

            /* g23 = gcd(v10, v11) */
            a = v10;
            b = v11;
            for (;;) {
                vbool64_t m = __riscv_vmsne_vx_i64m1_b64(b, 0, vlmax);
                if (__riscv_vcpop_m_b64(m, vlmax) == 0) {
                    break;
                }
                vint64m1_t r = __riscv_vrem_vv_i64m1_m(m, a, b, vlmax);
                a = __riscv_vmerge_vvm_i64m1(a, b, m, vlmax);
                b = __riscv_vmerge_vvm_i64m1(b, r, m, vlmax);
            }
            vint64m1_t g23 = a;

            /* g = gcd(g01, g23) */
            a = g01;
            b = g23;
            for (;;) {
                vbool64_t m = __riscv_vmsne_vx_i64m1_b64(b, 0, vlmax);
                if (__riscv_vcpop_m_b64(m, vlmax) == 0) {
                    break;
                }
                vint64m1_t r = __riscv_vrem_vv_i64m1_m(m, a, b, vlmax);
                a = __riscv_vmerge_vvm_i64m1(a, b, m, vlmax);
                b = __riscv_vmerge_vvm_i64m1(b, r, m, vlmax);
            }
            vint64m1_t vg = a;

            __riscv_vse64_v_i64m1_m(mask, (int64_t *)(out_row + c), vg, vlmax);
            vtotal = __riscv_vadd_vv_i64m1(vtotal, vg, vlmax);
        }
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vtotal, vzero, vlmax);
    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, red, 1);
    return total;
}
