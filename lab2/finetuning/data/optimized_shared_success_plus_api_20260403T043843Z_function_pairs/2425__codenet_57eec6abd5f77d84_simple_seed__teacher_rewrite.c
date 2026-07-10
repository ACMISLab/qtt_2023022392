/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2425
 * Dataset record id: teacher::codenet_57eec6abd5f77d84_simple_seed::grounded_direct_v1
 * sample_id: codenet_57eec6abd5f77d84_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void relax_costs_simple(int num, const int *E, const int *V, const int *L, int *C, int none)
{
    for (int i = 0; i < num; i++) {
        if (E[i] == none || V[i] == none) continue;
        int ci = C[i];
        for (int j = 0; j < num; j++) {
            int lij = L[i * num + j];
            if (E[j] != none && V[j] == none && lij != none) {
                int cand = ci + lij;
                if (C[j] == none || cand < C[j]) C[j] = cand;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_costs_simple(int num, const int *E, const int *V, const int *L, int *C, int none)
{
    for (int i = 0; i < num; i++) {
        if (E[i] == none || V[i] == none) continue;

        int ci = C[i];
        const int *Li = L + (size_t)i * (size_t)num;

        for (int j = 0; j < num;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(num - j));

            vint32m1_t vE = __riscv_vle32_v_i32m1((const int32_t *)(E + j), vl);
            vint32m1_t vV = __riscv_vle32_v_i32m1((const int32_t *)(V + j), vl);
            vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(Li + j), vl);
            vint32m1_t vC = __riscv_vle32_v_i32m1((const int32_t *)(C + j), vl);

            vbool32_t mE = __riscv_vmsne_vx_i32m1_b32(vE, none, vl);
            vbool32_t mV = __riscv_vmseq_vx_i32m1_b32(vV, none, vl);
            vbool32_t mL = __riscv_vmsne_vx_i32m1_b32(vL, none, vl);
            vbool32_t m = __riscv_vmand_mm_b32(mE, mV, vl);
            m = __riscv_vmand_mm_b32(m, mL, vl);

            vint32m1_t vCand = __riscv_vadd_vx_i32m1(vL, (int32_t)ci, vl);
            vbool32_t mCnone = __riscv_vmseq_vx_i32m1_b32(vC, none, vl);
            vbool32_t mClt = __riscv_vmslt_vv_i32m1_b32(vCand, vC, vl);
            vbool32_t mC = __riscv_vmor_mm_b32(mCnone, mClt, vl);
            vbool32_t mUpd = __riscv_vmand_mm_b32(m, mC, vl);

            vint32m1_t vNew = __riscv_vmerge_vvm_i32m1(vC, vCand, mUpd, vl);
            __riscv_vse32_v_i32m1((int32_t *)(C + j), vNew, vl);

            j += (int)vl;
        }
    }
}
