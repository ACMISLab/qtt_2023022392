/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5793
 * Dataset record id: teacher::codenet_f13e8cc024267a58_simple_seed::grounded_direct_v1
 * sample_id: codenet_f13e8cc024267a58_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_pair_concat_like(const int *s, int n, int *out) {
    for (int i = 0; i < n; ++i) {
        int r = n - 1 - i;
        int s0 = s[i];
        int s1 = s[n + i];
        int s2 = s[2 * n + i];
        int s3 = s[3 * n + r];
        int base = 8 * i;
        out[base + 0] = s0 + s2;
        out[base + 1] = s2 + s0;
        out[base + 2] = s0 + s3;
        out[base + 3] = s3 + s0;
        out[base + 4] = s1 + s2;
        out[base + 5] = s2 + s1;
        out[base + 6] = s1 + s3;
        out[base + 7] = s3 + s1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_pair_concat_like(const int *s, int n, int *out)
{
    if (n <= 0) return;

    const int32_t *s32 = (const int32_t *)s;
    int32_t *out32 = (int32_t *)out;

    const int32_t *p0 = s32;
    const int32_t *p1 = s32 + n;
    const int32_t *p2 = s32 + 2 * n;
    const int32_t *p3 = s32 + 3 * n;

    const ptrdiff_t out_stride = (ptrdiff_t)(8 * (ptrdiff_t)sizeof(int32_t));
    const ptrdiff_t rev_stride = -(ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1(p0 + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1 + i, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2 + i, vl);
        const int32_t *p3_base = p3 + (n - 1 - i);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(p3_base, rev_stride, vl);

        vint32m1_t v02 = __riscv_vadd_vv_i32m1(v0, v2, vl);
        vint32m1_t v03 = __riscv_vadd_vv_i32m1(v0, v3, vl);
        vint32m1_t v12 = __riscv_vadd_vv_i32m1(v1, v2, vl);
        vint32m1_t v13 = __riscv_vadd_vv_i32m1(v1, v3, vl);

        int32_t *out_base = out32 + (size_t)8 * (size_t)i;
        __riscv_vsse32_v_i32m1(out_base + 0, out_stride, v02, vl);
        __riscv_vsse32_v_i32m1(out_base + 1, out_stride, v02, vl);
        __riscv_vsse32_v_i32m1(out_base + 2, out_stride, v03, vl);
        __riscv_vsse32_v_i32m1(out_base + 3, out_stride, v03, vl);
        __riscv_vsse32_v_i32m1(out_base + 4, out_stride, v12, vl);
        __riscv_vsse32_v_i32m1(out_base + 5, out_stride, v12, vl);
        __riscv_vsse32_v_i32m1(out_base + 6, out_stride, v13, vl);
        __riscv_vsse32_v_i32m1(out_base + 7, out_stride, v13, vl);

        i += (int)vl;
    }
}
