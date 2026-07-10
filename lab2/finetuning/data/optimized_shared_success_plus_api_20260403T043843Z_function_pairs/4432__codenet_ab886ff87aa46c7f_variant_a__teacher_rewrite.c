/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4432
 * Dataset record id: teacher::codenet_ab886ff87aa46c7f_variant_a::grounded_direct_v1
 * sample_id: codenet_ab886ff87aa46c7f_variant_a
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
int stride_filter_reduce(const int *values, int n, int *active, int *partial) {
    int total = 0;

    for (int i = 0; i < n; ++i) {
        active[i] = values[i] > 1 ? 1 : 0;
        partial[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int pivot = *(values + i);
        int step = i + 1;

        for (int j = i + step; j < n; j += step) {
            if (active[j] && (*(values + j) % pivot) == 0) {
                active[j] = 0;
            } else if (active[j]) {
                partial[i] += *(values + j);
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            total += values[i];
        } else if ((i & 1) == 0) {
            total -= values[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_reduce(const int *values, int n, int *active, int *partial)
{
    int total = 0;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vle32_v_i32m1(values + i, vl);
        vbool32_t mgt1 = __riscv_vmsgt_vx_i32m1_b32(vvals, 1, vl);

        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vactive = __riscv_vmerge_vvm_i32m1(vzero, vone, mgt1, vl);

        __riscv_vse32_v_i32m1(active + i, vactive, vl);
        __riscv_vse32_v_i32m1(partial + i, vzero, vl);

        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int pivot = values[i];
        int step = i + 1;

        for (int j = i + step; j < n; j += step) {
            if (active[j] && (values[j] % pivot) == 0) {
                active[j] = 0;
            } else if (active[j]) {
                partial[i] += values[j];
            }
        }
    }

    if (n > 0) {
        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vvals = __riscv_vle32_v_i32m1(values + i, vl);
            vint32m1_t vact = __riscv_vle32_v_i32m1(active + i, vl);
            vbool32_t mactive = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);

            vbool32_t minactive = __riscv_vmnot_m_b32(mactive, vl);
            vbool32_t minactive_even = __riscv_vmand_mm_b32(minactive, meven, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vvals, mactive, vl);

            vint32m1_t vneg = __riscv_vneg_v_i32m1(vvals, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, minactive_even, vl);

            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vcontrib, vl);

            i += (int)vl;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        total = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}
