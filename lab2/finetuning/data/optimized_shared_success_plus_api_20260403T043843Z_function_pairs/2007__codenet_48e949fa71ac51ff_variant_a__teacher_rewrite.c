/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2007
 * Dataset record id: teacher::codenet_48e949fa71ac51ff_variant_a::grounded_direct_v1
 * sample_id: codenet_48e949fa71ac51ff_variant_a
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
int accumulate_offset_strides(const int *a, int n, int base, int stride) {
    int ret = 0;
    if (!a || n <= 0 || stride <= 0) return 0;
    if (base >= n) base = n - 1;

    for (int i = 0; i < 10; ++i) {
        int start = base - i;
        if (start < 0) break;

        for (int j = start; j < n; j += stride) {
            int v = *(a + j);
            if (v > 0) {
                ret += v;
            } else if (v < 0) {
                ret -= v;
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_offset_strides(const int *a, int n, int base, int stride) {
    if (!a || n <= 0 || stride <= 0) return 0;
    if (base >= n) base = n - 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int ret = 0;

    for (int i = 0; i < 10; ++i) {
        int start = base - i;
        if (start < 0) break;

        int count = ((n - 1 - start) / stride) + 1;
        int k = 0;
        for (; k + (int)vlmax <= count; k += (int)vlmax) {
            const int32_t *base_ptr = (const int32_t *)(a + start + k * stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vlmax);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vlmax);
            vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vlmax);
            vint32m1_t vabs = __riscv_vsub_vv_i32m1(x, sign, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vlmax);
        }

        for (; k < count; ++k) {
            int v = a[start + k * stride];
            if (v > 0) {
                ret += v;
            } else if (v < 0) {
                ret -= v;
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    ret += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return ret;
}
