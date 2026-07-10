/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1949
 * Dataset record id: teacher::codenet_46844bbee42f5997_variant_a::grounded_direct_v1
 * sample_id: codenet_46844bbee42f5997_variant_a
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
int normalize_stride_by_gcd(int *arr, int n, int stride, int clamp_min) {
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int idx = 0;
    int running_gcd = 0;
    int changed = 0;

    while (idx < n) {
        int value = arr[idx];
        int a = value < 0 ? -value : value;
        int b = running_gcd < 0 ? -running_gcd : running_gcd;

        while (a != 0) {
            int t = a;
            a = b % a;
            b = t;
        }

        running_gcd = b;

        if (running_gcd > 1 && value % running_gcd == 0) {
            int reduced = value / running_gcd;
            if (reduced < clamp_min) {
                reduced = clamp_min;
            }
            if (reduced != value) {
                arr[idx] = reduced;
                changed++;
            }
        }

        idx += stride;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_stride_by_gcd(int *arr, int n, int stride, int clamp_min)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int running_gcd = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int count = (n - 1) / stride + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        int32_t gcd_buf[vl];
        for (size_t lane = 0; lane < vl; ++lane) {
            int idx = (i + (int)lane) * stride;
            int value = arr[idx];
            int a = value < 0 ? -value : value;
            int b = running_gcd < 0 ? -running_gcd : running_gcd;

            while (a != 0) {
                int t = a;
                a = b % a;
                b = t;
            }

            running_gcd = b;
            gcd_buf[lane] = (int32_t)running_gcd;
        }

        vint32m1_t vval;
        if (stride == 1) {
            vval = __riscv_vle32_v_i32m1(arr + i, vl);
        } else {
            vval = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        }

        vint32m1_t vgcd = __riscv_vle32_v_i32m1(gcd_buf, vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vgcd, 1, vl);

        vint32m1_t vdiv = __riscv_vmax_vx_i32m1(vgcd, 1, vl);
        vint32m1_t vred = __riscv_vdiv_vv_i32m1(vval, vdiv, vl);
        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vred, clamp_min, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vval, vclamp, m_gt1, vl);

        vbool32_t m_ne = __riscv_vmsne_vv_i32m1_b32(vout, vval, vl);
        vbool32_t m_ch = __riscv_vmand_mm_b32(m_gt1, m_ne, vl);
        vchg = __riscv_vadd_vx_i32m1_m(m_ch, vchg, 1, vl);

        if (stride == 1) {
            __riscv_vse32_v_i32m1(arr + i, vout, vl);
        } else {
            __riscv_vsse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vout, vl);
        }

        i += (int)vl;
        if (running_gcd == 1) {
            break;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vchg, vzero, vlmax);
    int changed = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    return changed;
}
