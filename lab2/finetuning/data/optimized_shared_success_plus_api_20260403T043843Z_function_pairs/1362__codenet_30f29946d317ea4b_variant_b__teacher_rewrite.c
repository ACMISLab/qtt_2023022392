/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1362
 * Dataset record id: teacher::codenet_30f29946d317ea4b_variant_b::grounded_direct_v1
 * sample_id: codenet_30f29946d317ea4b_variant_b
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
void matrix_block_gcd_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (!src || !dst || rows < 2 || cols < 2 || src_stride < cols || dst_stride < (cols - 1)) {
        return;
    }

    int i = 0;
    while (i < rows - 1) {
        int j = 0;
        while (j < cols - 1) {
            long top = (long)src[i * src_stride + j] + src[i * src_stride + j + 1];
            long bottom = (long)src[(i + 1) * src_stride + j] + src[(i + 1) * src_stride + j + 1];

            if (top < 0) top = -top;
            if (bottom < 0) bottom = -bottom;

            long g;
            if (top == 0) {
                g = bottom;
            } else if (bottom == 0) {
                g = top;
            } else {
                long a = top;
                long b = bottom;
                long r = a % b;
                while (r != 0) {
                    a = b;
                    b = r;
                    r = a % b;
                }
                g = b;
            }

            dst[i * dst_stride + j] = (int)g;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_block_gcd_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 2 || cols < 2 || src_stride < cols || dst_stride < (cols - 1)) {
        return;
    }

    int limit = cols - 1;
    for (int i = 0; i < rows - 1; ++i) {
        const int *row0 = src + (ptrdiff_t)i * (ptrdiff_t)src_stride;
        const int *row1 = src + (ptrdiff_t)(i + 1) * (ptrdiff_t)src_stride;
        int *drow = dst + (ptrdiff_t)i * (ptrdiff_t)dst_stride;

        for (int j = 0; j < limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));

            vint32m1_t v0a32 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j), vl);
            vint32m1_t v0b32 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j + 1), vl);
            vint32m1_t v1a32 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j), vl);
            vint32m1_t v1b32 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j + 1), vl);

            vint64m2_t v0a64 = __riscv_vsext_vf2_i64m2(v0a32, vl);
            vint64m2_t v0b64 = __riscv_vsext_vf2_i64m2(v0b32, vl);
            vint64m2_t v1a64 = __riscv_vsext_vf2_i64m2(v1a32, vl);
            vint64m2_t v1b64 = __riscv_vsext_vf2_i64m2(v1b32, vl);

            vint64m2_t top = __riscv_vadd_vv_i64m2(v0a64, v0b64, vl);
            vint64m2_t bot = __riscv_vadd_vv_i64m2(v1a64, v1b64, vl);

            vbool32_t top_neg = __riscv_vmslt_vx_i64m2_b32(top, 0, vl);
            vbool32_t bot_neg = __riscv_vmslt_vx_i64m2_b32(bot, 0, vl);

            vint64m2_t top_abs = __riscv_vmerge_vvm_i64m2(top, __riscv_vneg_v_i64m2(top, vl), top_neg, vl);
            vint64m2_t bot_abs = __riscv_vmerge_vvm_i64m2(bot, __riscv_vneg_v_i64m2(bot, vl), bot_neg, vl);

            vuint64m2_t a = __riscv_vreinterpret_v_i64m2_u64m2(top_abs);
            vuint64m2_t b = __riscv_vreinterpret_v_i64m2_u64m2(bot_abs);

            vbool32_t active = __riscv_vmsne_vx_u64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vuint64m2_t r = __riscv_vremu_vv_u64m2_m(active, a, b, vl);
                vuint64m2_t a_new = __riscv_vmerge_vvm_u64m2(a, b, active, vl);
                vuint64m2_t b_new = __riscv_vmerge_vvm_u64m2(b, r, active, vl);
                a = a_new;
                b = b_new;
                active = __riscv_vmsne_vx_u64m2_b32(b, 0, vl);
            }

            vuint32m1_t out_u32 = __riscv_vnsrl_wx_u32m1(a, 0, vl);
            vint32m1_t out_i32 = __riscv_vreinterpret_v_u32m1_i32m1(out_u32);
            __riscv_vse32_v_i32m1((int32_t *)(drow + j), out_i32, vl);

            j += (int)vl;
        }
    }
}
