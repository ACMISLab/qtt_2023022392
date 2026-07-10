/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0496
 * Dataset record id: teacher::codenet_0e7ec366e9fd3437_variant_a::grounded_direct_v1
 * sample_id: codenet_0e7ec366e9fd3437_variant_a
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
int capped_stride_diff_reduce(const int *a, const int *b, int *out, int count, int stride, int cap) {
    int total = 0;
    for (int i = 0, idx = 0; i < count; ++i, idx += stride) {
        int diff = a[idx] - b[idx];
        if (diff > cap) {
            out[i] = cap;
        } else if (diff < -cap) {
            out[i] = -cap;
        } else {
            out[i] = diff;
        }
        total += out[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int capped_stride_diff_reduce(const int *a, const int *b, int *out, int count, int stride, int cap)
{
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int neg_cap = -cap;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        ptrdiff_t base_index = (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1(a + base_index, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(b + base_index, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, cap, vl);
        vclamp = __riscv_vmax_vx_i32m1(vclamp, neg_cap, vl);

        __riscv_vse32_v_i32m1(out + i, vclamp, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vclamp, vl);
        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);

    int total = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&total, vred, vl1);
    return total;
}
