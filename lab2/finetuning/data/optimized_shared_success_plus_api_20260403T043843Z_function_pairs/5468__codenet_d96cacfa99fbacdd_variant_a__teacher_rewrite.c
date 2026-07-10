/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5468
 * Dataset record id: teacher::codenet_d96cacfa99fbacdd_variant_a::grounded_direct_v1
 * sample_id: codenet_d96cacfa99fbacdd_variant_a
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
int stride_gcd_clamp(int *arr, int n, int stride, int clamp_min, int *out_gcd) {
    if (arr == 0 || out_gcd == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int changed = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (a != 0 && b != 0) {
                    if (a >= b) {
                        a %= b;
                    } else {
                        b %= a;
                    }
                }
                g = (a != 0) ? a : b;
            }
        }

        if (arr[i] < clamp_min) {
            arr[i] = clamp_min;
            changed++;
        }
    }

    *out_gcd = g;
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_clamp(int *arr, int n, int stride, int clamp_min, int *out_gcd)
{
    if (arr == 0 || out_gcd == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (a != 0 && b != 0) {
                    if (a >= b) {
                        a %= b;
                    } else {
                        b %= a;
                    }
                }
                g = (a != 0) ? a : b;
            }
        }
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vacc = vzero;

    for (int base = 0; base < count; base += (int)vlmax) {
        int rem = count - base;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vlmax);
        int *ptr = arr + (ptrdiff_t)base * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)ptr, byte_stride, vlmax);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, clamp_min, vlmax);
        vbool32_t m_change = __riscv_vmand_mm_b32(m, m_lt, vlmax);

        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(v, clamp_min, vlmax);
        __riscv_vsse32_v_i32m1_m(m, (int32_t *)ptr, byte_stride, vclamp, vlmax);

        vint32m1_t vchg = __riscv_vmerge_vvm_i32m1(vzero, vone, m_change, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vchg, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t changed32 = 0;
    __riscv_vse32_v_i32m1(&changed32, vred, 1);

    *out_gcd = g;
    return (int)changed32;
}
