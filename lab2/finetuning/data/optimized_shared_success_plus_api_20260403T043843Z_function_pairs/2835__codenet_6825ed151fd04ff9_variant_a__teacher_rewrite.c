/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2835
 * Dataset record id: teacher::codenet_6825ed151fd04ff9_variant_a::grounded_direct_v1
 * sample_id: codenet_6825ed151fd04ff9_variant_a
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
int gcd_reduce_stride(const int *arr, int n, int stride){
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int idx = 0;
    int x = arr[idx];
    if (x < 0) x = -x;
    idx += stride;

    while (idx < n) {
        int y = *(arr + idx);
        if (y < 0) y = -y;

        if (x < y) {
            int tmp = x;
            x = y;
            y = tmp;
        }

        while (y > 0) {
            int tmp = x % y;
            x = y;
            y = tmp;
        }

        idx += stride;
    }

    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int x = 0;
    int processed = 0;
    while (processed < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

        const int *base = arr + (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        vint32m1_t vg = __riscv_vmax_vv_i32m1(v, vneg, vl);

        size_t rvl = vl;
        while (rvl > 1) {
            size_t half = (rvl + 1) >> 1;
            vint32m1_t vupper = __riscv_vslidedown_vx_i32m1(vg, half, rvl);

            vint32m1_t a = vg;
            vint32m1_t b = vupper;
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, rvl);
            while (__riscv_vcpop_m_b32(m, rvl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b, rvl);
                a = __riscv_vmerge_vvm_i32m1(a, b, m, rvl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, m, rvl);
                m = __riscv_vmsne_vx_i32m1_b32(b, 0, rvl);
            }

            vg = a;
            rvl = half;
        }

        int y = __riscv_vmv_x_s_i32m1_i32(vg);
        if (y < 0) y = -y;
        if (x < y) {
            int tmp = x;
            x = y;
            y = tmp;
        }
        while (y > 0) {
            int tmp = x % y;
            x = y;
            y = tmp;
        }

        processed += (int)vl;
    }

    return x;
}
