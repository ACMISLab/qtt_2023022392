/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1582
 * Dataset record id: teacher::codenet_387eaf286251e4b4_variant_a::grounded_direct_v1
 * sample_id: codenet_387eaf286251e4b4_variant_a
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
int stride_filtered_sum(int n, const int *values, int *active, int base_step, int cutoff) {
    if (n <= 0 || values == 0 || active == 0) {
        return 0;
    }
    if (base_step < 1) {
        base_step = 1;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && values[i] >= cutoff) {
            int jump = i + base_step;
            int j = i + jump;
            while (j < n) {
                active[j] = 0;
                j += jump;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += base_step) {
        const int *ptr = values + i;
        if (active[i]) {
            total += *ptr;
        } else if (*ptr > cutoff) {
            total -= (*ptr - cutoff);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filtered_sum(int n, const int *values, int *active, int base_step, int cutoff)
{
    if (n <= 0 || values == 0 || active == 0) {
        return 0;
    }
    if (base_step < 1) {
        base_step = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), ones, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && values[i] >= cutoff) {
            int jump = i + base_step;
            int j0 = i + jump;
            if (j0 < n) {
                int t = 1 + (n - 1 - j0) / jump;
                ptrdiff_t byte_stride = (ptrdiff_t)jump * (ptrdiff_t)sizeof(int);
                for (int k = 0; k < t; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(t - k));
                    vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                    int base_index = j0 + k * jump;
                    __riscv_vsse32_v_i32m1((int32_t *)(active + base_index), byte_stride, zeros, vl);
                    k += (int)vl;
                }
            }
        }
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, __riscv_vsetvl_e32m1((size_t)n));

    if (base_step == 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(active + i), vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, cutoff, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vv, cutoff, vl);
            vint32m1_t vcontrib =
                __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vneg, m_gt, vl);
            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vv, m_active, vl);

            vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vcontrib, vl);
            i += (int)vl;
        }

        vint32m1_t red =
            __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        return __riscv_vmv_x_s_i32m1_i32(red);
    }

    int count = 1 + (n - 1) / base_step;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)base_step * (ptrdiff_t)sizeof(int);
    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *vbase = values + k * base_step;
        const int *abase = active + k * base_step;

        vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)vbase, byte_stride, vl);
        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)abase, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, cutoff, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vv, cutoff, vl);
        vint32m1_t vcontrib =
            __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vneg, m_gt, vl);
        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vv, m_active, vl);

        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vcontrib, vl);
        k += (int)vl;
    }

    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
