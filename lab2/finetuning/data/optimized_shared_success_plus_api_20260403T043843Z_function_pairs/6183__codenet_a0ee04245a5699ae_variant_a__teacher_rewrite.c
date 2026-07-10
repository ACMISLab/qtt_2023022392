/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6183
 * Dataset record id: teacher::codenet_a0ee04245a5699ae_variant_a::whitelist_strict_v1
 * sample_id: codenet_a0ee04245a5699ae_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long accumulate_strided_clipped_square(const int *src, int *dst, int n, int step, int weight, int clip) {
    if (src == 0 || dst == 0 || n <= 0 || step <= 0) {
        return 0;
    }
    if (clip < 0) {
        clip = -clip;
    }

    long long sum = 0;
    for (int i = 0; i < n; i += step) {
        int v = *(src + i);
        long long term = (long long)weight * v * v;

        if (term > clip) {
            dst[i] = clip;
        } else {
            dst[i] = (int)term;
        }

        sum += dst[i];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_strided_clipped_square(const int *src, int *dst, int n, int step, int weight, int clip)
{
    if (src == 0 || dst == 0 || n <= 0 || step <= 0) {
        return 0;
    }
    if (clip < 0) {
        clip = -clip;
    }

    const size_t count = (size_t)(n - 1) / (size_t)step + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e64m2(count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t base = 0;
    while (base < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - base);

        const int32_t *psrc = (const int32_t *)(src + base * (size_t)step);
        int32_t *pdst = (int32_t *)(dst + base * (size_t)step);

        vint32m1_t v = __riscv_vlse32_v_i32m1(psrc, byte_stride, vl);

        vint64m2_t v2 = __riscv_vwmul_vv_i64m2(v, v, vl);
        vint64m2_t term = __riscv_vmul_vx_i64m2(v2, (long long)weight, vl);
        vint64m2_t clipped = __riscv_vmin_vx_i64m2(term, (long long)clip, vl);

        vint32m1_t out = __riscv_vnsra_wx_i32m1(clipped, 0, vl);
        __riscv_vsse32_v_i32m1(pdst, byte_stride, out, vl);

        vint64m2_t out64 = __riscv_vwadd_vx_i64m2(out, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, out64, vl);

        base += vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    long long sum;
    __riscv_vse64_v_i64m1((int64_t *)&sum, vred, vl1);
    return sum;
}
