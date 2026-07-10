/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1903
 * Dataset record id: teacher::codenet_4432f8ae08fac685_variant_a::grounded_direct_v1
 * sample_id: codenet_4432f8ae08fac685_variant_a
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
int sieve_weighted_stride_sum(const int *values, int n, int stride, int *mask) {
    if (values == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    int selected_sum = 0;
    int skipped_sum = 0;

    for (int i = 2; i < n; ++i) {
        int cur = values[i * stride];
        if (mask[i] == 0) {
            selected_sum += cur;
            for (int k = i + i; k < n; k += i) {
                mask[k] = 1;
            }
        } else if ((i & 1) == 0 && cur > 0) {
            skipped_sum += cur;
        }
    }

    for (int i = 1; i < n; i += 2) {
        if (mask[i] == 0) {
            int v = values[i * stride];
            selected_sum += (v >= 0) ? (v / 2) : -((-v) / 2);
        }
    }

    return selected_sum - skipped_sum / 3;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_weighted_stride_sum(const int *values, int n, int stride, int *mask)
{
    if (values == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(mask + i), vz, vl);
        i += (int)vl;
    }

    int selected_sum = 0;
    int skipped_sum = 0;

    for (int i = 2; i < n; ++i) {
        int cur = values[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (mask[i] == 0) {
            selected_sum += cur;
            for (int k = i + i; k < n; k += i) {
                mask[k] = 1;
            }
        } else if (((i & 1) == 0) && cur > 0) {
            skipped_sum += cur;
        }
    }

    const int odd_count = n / 2;
    if (odd_count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)odd_count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        const ptrdiff_t mask_bstride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        const ptrdiff_t value_bstride =
            (ptrdiff_t)2 * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        int t = 0;
        while (t < odd_count) {
            int remaining = odd_count - t;
            const int idx0 = 1 + 2 * t;
            const int32_t *mptr = (const int32_t *)(mask + idx0);
            const int32_t *vptr =
                (const int32_t *)(values + (ptrdiff_t)idx0 * (ptrdiff_t)stride);

            vint32m1_t vm;
            vint32m1_t vv;

            if (remaining >= (int)vlmax) {
                vm = __riscv_vlse32_v_i32m1(mptr, mask_bstride, vlmax);
                vv = __riscv_vlse32_v_i32m1(vptr, value_bstride, vlmax);
                t += (int)vlmax;
            } else {
                vbool32_t m_tail =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                vm = __riscv_vlse32_v_i32m1_m(m_tail, mptr, mask_bstride, vlmax);
                vv = __riscv_vlse32_v_i32m1_m(m_tail, vptr, value_bstride, vlmax);
                vbool32_t m_inactive = __riscv_vmnot_m_b32(m_tail, vlmax);
                vm = __riscv_vmerge_vxm_i32m1(vm, 1, m_inactive, vlmax);
                vv = __riscv_vmerge_vxm_i32m1(vv, 0, m_inactive, vlmax);
                t = odd_count;
            }

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vm, 0, vlmax);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vlmax);

            vint32m1_t vaddend = __riscv_vmerge_vxm_i32m1(vzero, 1, mneg, vlmax);
            vint32m1_t vvadj = __riscv_vadd_vv_i32m1(vv, vaddend, vlmax);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vvadj, 1, vlmax);
            vint32m1_t vsel =
                __riscv_vmerge_vxm_i32m1(vhalf, 0, __riscv_vmnot_m_b32(m0, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vlmax);
        }

        vint32m1_t vred =
            __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        selected_sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    return selected_sum - skipped_sum / 3;
}
