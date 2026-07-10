/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7161
 * Dataset record id: teacher::codenet_fca3f12c94e55757_variant_a::grounded_direct_v1
 * sample_id: codenet_fca3f12c94e55757_variant_a
 * split: val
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
int accumulate_segmented_diff(const int *a, const int *b, int n, int stride, int clamp, int *marks)
{
    int i = 0;
    int total = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (i < n) {
        int diff = *(a + i * stride) - *(b + i * stride);

        if (diff > clamp) {
            diff = clamp;
            marks[i] = 1;
        } else if (diff < -clamp) {
            diff = -clamp;
            marks[i] = -1;
        } else {
            marks[i] = 0;
        }

        total += diff;
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_segmented_diff(const int *a, const int *b, int n, int stride, int clamp, int *marks)
{
    if (stride < 1) stride = 1;
    if (n <= 0) return 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    const size_t nsz = (size_t)n;
    const size_t limit = (nsz / vlmax) * vlmax;

    for (size_t i = 0; i < limit; i += vlmax) {
        const size_t vl = vlmax;

        const int32_t *pa = (const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *pb = (const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride);

        const vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vl);
        const vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vl);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);

        const vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vdiff, clamp, vl);
        const vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vdiff, -clamp, vl);

        vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, clamp, vl);
        vclamp = __riscv_vmax_vx_i32m1(vclamp, -clamp, vl);

        vint32m1_t vmarks = __riscv_vmv_v_x_i32m1(0, vl);
        vmarks = __riscv_vmerge_vxm_i32m1(vmarks, 1, m_hi, vl);
        vmarks = __riscv_vmerge_vxm_i32m1(vmarks, -1, m_lo, vl);
        __riscv_vse32_v_i32m1((int32_t *)(marks + i), vmarks, vl);

        const vint64m2_t vclamp64 = __riscv_vsext_vf2_i64m2(vclamp, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vclamp64, vl);
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t total = __riscv_vmv_x_s_i64m1_i64(vsum);

    for (size_t i = limit; i < nsz; i++) {
        int diff = a[(ptrdiff_t)i * (ptrdiff_t)stride] - b[(ptrdiff_t)i * (ptrdiff_t)stride];
        int mark = 0;
        if (diff > clamp) {
            diff = clamp;
            mark = 1;
        } else if (diff < -clamp) {
            diff = -clamp;
            mark = -1;
        }
        marks[i] = mark;
        total += diff;
    }

    return (int)total;
}
