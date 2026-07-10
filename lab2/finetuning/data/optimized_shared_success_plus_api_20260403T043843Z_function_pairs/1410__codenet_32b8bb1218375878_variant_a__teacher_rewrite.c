/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1410
 * Dataset record id: teacher::codenet_32b8bb1218375878_variant_a::grounded_direct_v1
 * sample_id: codenet_32b8bb1218375878_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int gcd_reduce_stride(const int *arr, int n, int stride) {
    int i = 0;
    int g = 0;
    if (stride <= 0) {
        stride = 1;
    }
    while (i < n) {
        int v = *(arr + i);
        if (v < 0) {
            v = -v;
        }
        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
        i += stride;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (stride <= 0) {
        stride = 1;
    }
    if (n <= 0) {
        return 0;
    }

    int64_t count64 = ((int64_t)n + (int64_t)stride - 1) / (int64_t)stride;
    if (count64 <= 0) {
        return 0;
    }
    int count = (int)count64;

    const int32_t *base = (const int32_t *)arr;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int step = 0; step < count; step += (int)vlmax) {
        int remaining = count - step;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *ptr = base + (ptrdiff_t)step * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1_m(m_valid, ptr, byte_stride, vlmax);
        vv = __riscv_vmerge_vvm_i32m1(vzero, vv, m_valid, vlmax);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vlmax);
        vv = __riscv_vmerge_vvm_i32m1(vv, vneg, m_neg, vlmax);

        vint32m1_t a = vacc;
        vint32m1_t b = vv;

        vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        while (__riscv_vfirst_m_b32(m_bnz, vlmax) >= 0) {
            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, m_bnz, vlmax);
            vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vlmax);

            a = __riscv_vmerge_vvm_i32m1(a, b, m_bnz, vlmax);
            b = __riscv_vmerge_vvm_i32m1(b, r, m_bnz, vlmax);
            m_bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        }

        vacc = a;
    }

    int32_t buf[vlmax];
    __riscv_vse32_v_i32m1(buf, vacc, vlmax);

    int g = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        int v = (int)buf[i];
        if (v == 0) {
            continue;
        }
        if (g == 0) {
            g = v;
        } else {
            int a = g;
            int b = v;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            g = a;
        }
    }

    return g;
}
