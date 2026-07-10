/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3854
 * Dataset record id: teacher::codenet_93915c1a7587f758_variant_a::grounded_direct_v1
 * sample_id: codenet_93915c1a7587f758_variant_a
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
int count_shifted_matches(const int *a, const int *b, int n, int step) {
    int total = 0;
    if (n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += step) {
        int ai = a[i];
        int local = 0;

        for (int j = 0; j < n; ++j) {
            int shifted = j + step;
            if (shifted >= n) {
                shifted -= n;
            }

            if (ai == b[shifted]) {
                local += 2;
            } else if (ai > b[j] && ((j - i) & 1) == 0) {
                local += 1;
            }
        }

        if (local > n / 2) {
            total += local;
        } else {
            total += local / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_shifted_matches(const int *a, const int *b, int n, int step)
{
    int total = 0;
    if (n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += step) {
        int ai = a[i];
        unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        int n1 = n - step;
        if (n1 < 0) {
            n1 = 0;
        }

        for (int j = 0; j < n1; ) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n1 - j));

            const vint32m1_t vbj = __riscv_vle32_v_i32m1(b + j, vl);
            const vint32m1_t vbshift = __riscv_vle32_v_i32m1(b + j + step, vl);

            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vbshift, ai, vl);
            const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vbj, ai, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (unsigned)j, vl);
            const vuint32m1_t vx = __riscv_vxor_vx_u32m1(vj, (unsigned)i, vl);
            const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vx, 1u, vl);
            const vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

            const vbool32_t mneq = __riscv_vmnot_m_b32(meq, vl);
            vbool32_t mgt = __riscv_vmand_mm_b32(mlt, meven, vl);
            mgt = __riscv_vmand_mm_b32(mgt, mneq, vl);

            vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vzero, 2, meq, vl);
            vadd = __riscv_vmerge_vxm_i32m1(vadd, 1, mgt, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

            j += (int)vl;
        }

        for (int j = n1; j < n; ) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - j));

            const vint32m1_t vbj = __riscv_vle32_v_i32m1(b + j, vl);
            const vint32m1_t vbshift = __riscv_vle32_v_i32m1(b + (j - n1), vl);

            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vbshift, ai, vl);
            const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vbj, ai, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (unsigned)j, vl);
            const vuint32m1_t vx = __riscv_vxor_vx_u32m1(vj, (unsigned)i, vl);
            const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vx, 1u, vl);
            const vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

            const vbool32_t mneq = __riscv_vmnot_m_b32(meq, vl);
            vbool32_t mgt = __riscv_vmand_mm_b32(mlt, meven, vl);
            mgt = __riscv_vmand_mm_b32(mgt, mneq, vl);

            vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vzero, 2, meq, vl);
            vadd = __riscv_vmerge_vxm_i32m1(vadd, 1, mgt, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int local = __riscv_vmv_x_s_i32m1_i32(vred);

        if (local > n / 2) {
            total += local;
        } else {
            total += local / 2;
        }
    }

    return total;
}
