/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4519
 * Dataset record id: teacher::codenet_aed14f4a5f444ff9_variant_a::grounded_direct_v1
 * sample_id: codenet_aed14f4a5f444ff9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int reverse_strided_conditional_scan(const int *src, int n, int stride, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0)
        return 0;

    int i = 0;
    int out = n - 1;
    int running = 0;

    while (i < n)
    {
        int v = src[i * stride];
        if (v >= 0)
            running += v;
        else if (running + v < 0)
            running = 0;
        else
            running += v;

        dst[out] = running;
        --out;
        ++i;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_strided_conditional_scan(const int *src, int n, int stride, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0)
        return 0;

    int i = 0;
    int out = n - 1;
    int running = 0;
    ptrdiff_t byte_stride_in = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t byte_stride_out = -(ptrdiff_t)sizeof(int);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride),
                                              byte_stride_in, vl);

        vint32m1_t prefix = v;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, prefix, offset, vl);
            prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vl);
        }

        vint32m1_t s = __riscv_vadd_vx_i32m1(prefix, running, vl);
        vint32m1_t m = s;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(m, m, offset, vl);
            m = __riscv_vmin_vv_i32m1(m, shifted, vl);
        }

        vint32m1_t t = __riscv_vmin_vx_i32m1(m, 0, vl);
        vint32m1_t rvec = __riscv_vsub_vv_i32m1(s, t, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(dst + out), byte_stride_out, rvec, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(rvec, (size_t)(vl - 1), vl);
        running = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
        out -= (int)vl;
    }

    return running;
}
