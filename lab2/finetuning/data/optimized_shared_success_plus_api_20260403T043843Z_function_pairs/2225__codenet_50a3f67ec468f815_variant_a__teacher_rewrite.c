/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2225
 * Dataset record id: teacher::codenet_50a3f67ec468f815_variant_a::grounded_direct_v1
 * sample_id: codenet_50a3f67ec468f815_variant_a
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
int gcd_reduce_strided_window(const int *arr, int n, int stride, int min_value)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int acc = 0;

    while (idx < n) {
        int v = arr[idx];
        if (v < 0) {
            v = -v;
        }

        if (v >= min_value) {
            if (acc == 0) {
                acc = v;
            } else {
                int a = acc;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                acc = a;
            }
        }

        if (acc == 1) {
            return 1;
        }
        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_strided_window(const int *arr, int n, int stride, int min_value)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    long byte_stride = (long)stride * (long)sizeof(int);
    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(count - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (long)i * (long)stride, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

        vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(vabs, min_value, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vabs, mkeep, vl);

        vint32m1_t a = vacc;
        vint32m1_t b = vsel;
        for (;;) {
            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            if (__riscv_vcpop_m_b32(mb, vl) == 0) {
                break;
            }
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, mb, vl);
            vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vl);
            a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
            b = __riscv_vmerge_vvm_i32m1(b, r, mb, vl);
        }
        vacc = a;
        i += (int)vl;
    }

    int lane_buf[vlmax];
    __riscv_vse32_v_i32m1(lane_buf, vacc, vlmax);

    int acc = 0;
    for (unsigned long i = 0; i < vlmax; ++i) {
        int v = lane_buf[i];
        if (v != 0) {
            if (acc == 0) {
                acc = v;
            } else {
                int a = acc;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                acc = a;
            }
            if (acc == 1) {
                break;
            }
        }
    }

    return acc;
}
