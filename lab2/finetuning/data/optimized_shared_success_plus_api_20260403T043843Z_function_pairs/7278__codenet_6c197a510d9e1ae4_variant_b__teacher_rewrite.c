/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7278
 * Dataset record id: teacher::codenet_6c197a510d9e1ae4_variant_b::grounded_direct_v1
 * sample_id: codenet_6c197a510d9e1ae4_variant_b
 * split: test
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
int build_block_digit_score(const int *src, int rows, int cols, int stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || stride < cols || dst_stride < (cols - 2))
    {
        return 0;
    }

    int written = 0;
    for (int i = 1; i < rows - 1; ++i)
    {
        for (int j = 1; j < cols - 1; ++j)
        {
            int neighborhood_sum = 0;
            for (int r = -1; r <= 1; ++r)
            {
                const int *row_ptr = src + (i + r) * stride + (j - 1);
                neighborhood_sum += row_ptr[0] + row_ptr[1] + row_ptr[2];
            }

            int code = 0;
            int place = 1;
            for (int r = -1; r <= 1; ++r)
            {
                int v = src[(i + r) * stride + (j + r)];
                int digit = (v >= 0) ? (v % 10) : ((-v) % 10);
                code += digit * place;
                place *= 10;
            }

            dst[(i - 1) * dst_stride + (j - 1)] = neighborhood_sum + code;
            ++written;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_digit_score(const int *src, int rows, int cols, int stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || stride < cols || dst_stride < (cols - 2))
    {
        return 0;
    }

    int out_cols = cols - 2;
    int written = (rows - 2) * out_cols;

    for (int i = 1; i < rows - 1; ++i)
    {
        const int *row_m1 = src + (i - 1) * stride;
        const int *row_0 = src + i * stride;
        const int *row_p1 = src + (i + 1) * stride;
        int *dst_row = dst + (i - 1) * dst_stride;

        int off = 0;
        while (off < out_cols)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - off));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + off, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + off + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + off + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + off, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + off + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + off + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + off, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + off + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + off + 2, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v10, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v11, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v12, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v20, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v21, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v22, vl);

            vint32m1_t sa = __riscv_vsra_vx_i32m1(v00, 31, vl);
            vint32m1_t sb = __riscv_vsra_vx_i32m1(v11, 31, vl);
            vint32m1_t sc = __riscv_vsra_vx_i32m1(v22, 31, vl);
            vint32m1_t aa = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v00, sa, vl), sa, vl);
            vint32m1_t ab = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v11, sb, vl), sb, vl);
            vint32m1_t ac = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v22, sc, vl), sc, vl);
            vint32m1_t da = __riscv_vrem_vx_i32m1(aa, 10, vl);
            vint32m1_t db = __riscv_vrem_vx_i32m1(ab, 10, vl);
            vint32m1_t dc = __riscv_vrem_vx_i32m1(ac, 10, vl);

            vint32m1_t code = __riscv_vadd_vv_i32m1(da, __riscv_vmul_vx_i32m1(db, 10, vl), vl);
            code = __riscv_vadd_vv_i32m1(code, __riscv_vmul_vx_i32m1(dc, 100, vl), vl);

            vint32m1_t outv = __riscv_vadd_vv_i32m1(s0, code, vl);
            __riscv_vse32_v_i32m1(dst_row + off, outv, vl);

            off += (int)vl;
        }
    }

    return written;
}
