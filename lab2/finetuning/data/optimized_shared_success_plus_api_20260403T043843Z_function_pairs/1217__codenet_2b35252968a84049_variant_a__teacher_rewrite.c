/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1217
 * Dataset record id: teacher::codenet_2b35252968a84049_variant_a::grounded_direct_v1
 * sample_id: codenet_2b35252968a84049_variant_a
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
int remove_min_stride_clip(int *a, int n, int stride, int clip, long long *sum_out)
{
    int scan, min_idx, min_val;
    int *dst, *src;
    int i, v;
    long long acc;

    if (sum_out != 0) {
        *sum_out = 0;
    }
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    scan = 0;
    min_idx = 0;
    min_val = a[0];
    while (scan < n) {
        if (a[scan] < min_val) {
            min_val = a[scan];
            min_idx = scan;
        }
        scan += stride;
    }

    dst = a + min_idx;
    src = dst + 1;
    while (src < a + n) {
        *dst = *src;
        dst++;
        src++;
    }
    n--;

    acc = 0;
    i = 0;
    while (i < n) {
        v = a[i];
        if ((i % stride) == 0) {
            if (v < clip) {
                v = clip;
            }
            acc += v;
        } else if (v < 0) {
            v = 0;
        }
        a[i] = v;
        i++;
    }

    if (sum_out != 0) {
        *sum_out = acc;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remove_min_stride_clip(int *a, int n, int stride, int clip, long long *sum_out)
{
    int scan, min_idx, min_val;
    int *dst, *src;
    long long acc = 0;

    if (sum_out != 0) {
        *sum_out = 0;
    }
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    scan = 0;
    min_idx = 0;
    min_val = a[0];
    while (scan < n) {
        if (a[scan] < min_val) {
            min_val = a[scan];
            min_idx = scan;
        }
        scan += stride;
    }

    dst = a + min_idx;
    src = dst + 1;
    {
        int remaining = n - min_idx - 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)src, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, vx, vl);
            src += (int)vl;
            dst += (int)vl;
            remaining -= (int)vl;
        }
    }
    n--;

    if (n > 0) {
        if (stride == 1) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int i = 0; i < n; i += (int)vlmax) {
                int remaining = n - i;
                vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                vint32m1_t vx = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(a + i), vlmax);
                vx = __riscv_vmax_vx_i32m1(vx, clip, vlmax);

                size_t store_vl = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
                __riscv_vse32_v_i32m1((int32_t *)(a + i), vx, store_vl);

                vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vlmax);
                vacc = __riscv_vadd_vv_i64m2_m(m_active, vacc, vx64, vlmax);
            }

            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
            acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        } else {
            int nb = (n + stride - 1) / stride;
            if (nb == 1) {
                int v0 = a[0];
                if (v0 < clip) {
                    v0 = clip;
                }
                a[0] = v0;
                acc = (long long)v0;
            } else {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)nb);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

                for (int j = 0; j < nb; j += (int)vlmax) {
                    int remaining = nb - j;
                    vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                    const int32_t *base = (const int32_t *)(a + (long long)j * stride);

                    vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m_active, base, byte_stride, vlmax);
                    vx = __riscv_vmax_vx_i32m1(vx, clip, vlmax);

                    size_t store_vl = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
                    __riscv_vsse32_v_i32m1((int32_t *)(a + (long long)j * stride), byte_stride, vx, store_vl);

                    vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vlmax);
                    vacc = __riscv_vadd_vv_i64m2_m(m_active, vacc, vx64, vlmax);
                }

                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
                acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
            }

            for (int base = 0; base < n; base += stride) {
                int start = base + 1;
                if (start >= n) {
                    break;
                }
                int end = base + stride;
                if (end > n) {
                    end = n;
                }
                int run = end - start;
                int j = 0;
                while (j < run) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(run - j));
                    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(a + start + j), vl);
                    vx = __riscv_vmax_vx_i32m1(vx, 0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(a + start + j), vx, vl);
                    j += (int)vl;
                }
            }
        }
    }

    if (sum_out != 0) {
        *sum_out = acc;
    }
    return n;
}
