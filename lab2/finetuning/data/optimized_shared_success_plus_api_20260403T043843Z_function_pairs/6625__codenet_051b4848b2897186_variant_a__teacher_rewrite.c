/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6625
 * Dataset record id: teacher::codenet_051b4848b2897186_variant_a::grounded_direct_v1
 * sample_id: codenet_051b4848b2897186_variant_a
 * split: val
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
int strided_digit_reduce(const int *src, int n, int stride, int *marks) {
    int i = 0;
    int total_digits = 0;

    if (src == 0 || marks == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < n) {
        int x = *(src + i);
        unsigned int u;
        int digits = 1;

        if (x < 0) {
            u = (unsigned int)(-(x + 1)) + 1u;
        } else {
            u = (unsigned int)x;
        }

        while (u >= 10u) {
            u /= 10u;
            digits++;
        }

        total_digits += digits;

        if (digits > 2) {
            *(marks + i) += digits;
        } else {
            *(marks + i) -= 1;
        }

        i += stride;
    }

    return total_digits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_digit_reduce(const int *src, int n, int stride, int *marks)
{
    if (src == 0 || marks == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = n / stride;
    if ((n % stride) != 0) {
        count += 1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vtotal_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const int int_min = (-2147483647 - 1);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        ptrdiff_t base_index = (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + base_index, byte_stride, vl);
        vint32m1_t vmarks = __riscv_vlse32_v_i32m1(marks + base_index, byte_stride, vl);

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vsrc, 31, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vsrc, vsign, vl), vsign, vl);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl), vdigits, 1, vl);
        vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vsrc, int_min, vl), vdigits, 9, vl);

        vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vdigits, vl);

        vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vdigits, 2, vl);
        vint32m1_t vflag = __riscv_vmv_v_x_i32m1(0, vl);
        vflag = __riscv_vadd_vx_i32m1_m(mgt2, vflag, 1, vl);

        vint32m1_t vdigits_p1 = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vint32m1_t vdelta_add = __riscv_vmul_vv_i32m1(vflag, vdigits_p1, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vmarks, vdelta_add, vl);
        vout = __riscv_vadd_vx_i32m1(vout, -1, vl);
        __riscv_vsse32_v_i32m1(marks + base_index, byte_stride, vout, vl);

        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal_acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
