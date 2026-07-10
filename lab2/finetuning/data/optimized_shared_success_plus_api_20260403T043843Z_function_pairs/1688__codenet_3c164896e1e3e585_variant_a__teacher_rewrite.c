/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1688
 * Dataset record id: teacher::codenet_3c164896e1e3e585_variant_a::grounded_direct_v1
 * sample_id: codenet_3c164896e1e3e585_variant_a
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
int reduce_harmonic_candidates(const int *samples, int n, int stride, int threshold, unsigned char *suppressed)
{
    if (!samples || !suppressed || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        suppressed[i] = 0;
    }

    for (int i = 1; i < n; ++i) {
        int base = samples[i];
        if (base < threshold) {
            continue;
        }

        for (int j = i + i; j < n; j += i) {
            if (samples[j] <= base) {
                suppressed[j] = 1;
            }
        }
    }

    int sum = 0;
    for (int k = 0; k < n; k += stride) {
        if (suppressed[k]) {
            sum += samples[k] / 4;
        } else {
            sum += samples[k];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_harmonic_candidates(const int *samples, int n, int stride, int threshold, unsigned char *suppressed)
{
    if (!samples || !suppressed || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(suppressed + i), vz, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        int base = samples[i];
        if (base < threshold) {
            continue;
        }

        for (int j = i + i; j < n; j += i) {
            if (samples[j] <= base) {
                suppressed[j] = 1;
            }
        }
    }

    const int m = (n + stride - 1) / stride;
    const ptrdiff_t sample_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t supp_bstride = (ptrdiff_t)stride;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int m_full = (vlmax > 0) ? (m / (int)vlmax) * (int)vlmax : 0;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < m_full; t += (int)vlmax) {
        const int *sbase = samples + (ptrdiff_t)t * (ptrdiff_t)stride;
        const unsigned char *ubase = suppressed + (ptrdiff_t)t * (ptrdiff_t)stride;

        const vint32m1_t x = __riscv_vlse32_v_i32m1(sbase, sample_bstride, vlmax);
        const vuint8mf4_t supp8 = __riscv_vlse8_v_u8mf4((const uint8_t *)ubase, supp_bstride, vlmax);
        const vuint32m1_t supp32 = __riscv_vzext_vf4_u32m1(supp8, vlmax);
        const vbool32_t msupp = __riscv_vmsne_vx_u32m1_b32(supp32, 0, vlmax);

        vint32m1_t div4 = __riscv_vsra_vx_i32m1(x, 2, vlmax);
        const vint32m1_t rem = __riscv_vand_vx_i32m1(x, 3, vlmax);
        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(x, 0, vlmax);
        const vbool32_t mrem = __riscv_vmsne_vx_i32m1_b32(rem, 0, vlmax);
        const vbool32_t mfix = __riscv_vmand_mm_b32(mneg, mrem, vlmax);
        div4 = __riscv_vadd_vx_i32m1_m(mfix, div4, 1, vlmax);

        const vint32m1_t delta = __riscv_vsub_vv_i32m1(div4, x, vlmax);
        const vint32m1_t val = __riscv_vadd_vv_i32m1_m(msupp, x, delta, vlmax);

        const vint64m2_t val64 = __riscv_vsext_vf2_i64m2(val, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, val64, vlmax);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    long long sum64 = __riscv_vmv_x_s_i64m1_i64(vred);

    for (int t = m_full; t < m; ++t) {
        const int idx = t * stride;
        const int s = samples[idx];
        if (suppressed[idx]) {
            sum64 += (long long)(s / 4);
        } else {
            sum64 += (long long)s;
        }
    }

    return (int)sum64;
}
