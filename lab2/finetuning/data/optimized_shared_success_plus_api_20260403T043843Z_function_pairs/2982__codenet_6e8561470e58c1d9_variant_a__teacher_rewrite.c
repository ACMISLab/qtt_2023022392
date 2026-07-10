/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2982
 * Dataset record id: teacher::codenet_6e8561470e58c1d9_variant_a::grounded_direct_v1
 * sample_id: codenet_6e8561470e58c1d9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long adaptive_stride_reduce(const int *a, int n, int base_stride, unsigned int mask, int mod) {
    if (a == 0 || n <= 0 || base_stride <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    int stride = base_stride;
    int phase = 0;

    while (mask != 0U && stride <= n) {
        int start = phase % stride;
        int i = start;

        if ((mask & 1U) != 0U) {
            while (i < n) {
                long long v = a[i];
                if (((i / stride) & 1) == 0) {
                    acc += v * (phase + 1);
                } else {
                    acc -= v;
                }
                if (acc >= mod || acc <= -mod) {
                    acc %= mod;
                }
                i += stride;
            }
        } else {
            while (i < n) {
                long long v = a[i];
                if (v > 0) {
                    acc += v;
                } else {
                    acc -= v;
                }
                if (acc >= mod || acc <= -mod) {
                    acc %= mod;
                }
                i += stride;
            }
        }

        mask >>= 1U;
        phase += 1;
        if (stride > n / 2) {
            break;
        }
        stride *= 2;
    }

    acc %= mod;
    if (acc < 0) {
        acc += mod;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long adaptive_stride_reduce(const int *a, int n, int base_stride, unsigned int mask, int mod)
{
    if (a == 0 || n <= 0 || base_stride <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    int stride = base_stride;
    int phase = 0;

    while (mask != 0U && stride <= n) {
        int start = phase % stride;
        int total = ((n - 1 - start) / stride) + 1;

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int *base = a + start;

        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint64m2_t vacc = __riscv_vwmul_vx_i64m2(vzero32, 0, vl);

        if ((mask & 1U) != 0U) {
            const int mul = phase + 1;
            const int mul_plus1 = mul + 1;
            vint32m1_t vmul = __riscv_vmv_v_x_i32m1(mul, vl);

            for (int processed = 0; processed < total; processed += (int)vl) {
                const int remaining = total - processed;
                vbool32_t mask_tail = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)remaining, vl);
                const int32_t *ptr = (const int32_t *)(base + (ptrdiff_t)processed * (ptrdiff_t)stride);
                vint32m1_t vx = __riscv_vlse32_v_i32m1_m(mask_tail, ptr, byte_stride, vl);

                vint32m1_t vt = __riscv_vadd_vx_i32m1(vid_i, processed, vl);
                vint32m1_t vp = __riscv_vand_vx_i32m1(vt, 1, vl);
                vint32m1_t vtmp = __riscv_vmul_vx_i32m1(vp, mul_plus1, vl);
                vint32m1_t vcoeff = __riscv_vsub_vv_i32m1(vmul, vtmp, vl);
                vacc = __riscv_vwmacc_vv_i64m2_m(mask_tail, vacc, vx, vcoeff, vl);
            }
        } else {
            for (int processed = 0; processed < total; processed += (int)vl) {
                const int remaining = total - processed;
                vbool32_t mask_tail = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)remaining, vl);
                const int32_t *ptr = (const int32_t *)(base + (ptrdiff_t)processed * (ptrdiff_t)stride);
                vint32m1_t vx = __riscv_vlse32_v_i32m1_m(mask_tail, ptr, byte_stride, vl);

                vint32m1_t vsign = __riscv_vsra_vx_i32m1(vx, 31, vl);
                vint32m1_t vcoeff = __riscv_vor_vx_i32m1(vsign, 1, vl);
                vacc = __riscv_vwmacc_vv_i64m2_m(mask_tail, vacc, vx, vcoeff, vl);
            }
        }

        const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        (void)__riscv_vsetvl_e64m2((size_t)total);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vl);
        long long phase_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        acc += phase_sum;
        if (acc >= mod || acc <= -mod) {
            acc %= mod;
        }

        mask >>= 1U;
        phase += 1;
        if (stride > n / 2) {
            break;
        }
        stride *= 2;
    }

    acc %= mod;
    if (acc < 0) {
        acc += mod;
    }
    return acc;
}
