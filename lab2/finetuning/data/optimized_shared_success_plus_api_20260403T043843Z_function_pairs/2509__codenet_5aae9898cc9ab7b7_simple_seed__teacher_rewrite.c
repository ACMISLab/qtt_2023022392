/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2509
 * Dataset record id: teacher::codenet_5aae9898cc9ab7b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_5aae9898cc9ab7b7_simple_seed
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
void mark_prime_candidates(const int *numbers, int *flags, int n) {
    for (int i = 0; i < n; ++i) {
        int number = numbers[i];
        int is_candidate = number > 1;
        is_candidate = is_candidate && (number == 2 || (number % 2 != 0));
        flags[i] = is_candidate;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(const int *numbers, int *flags, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vnum =
            __riscv_vle32_v_i32m1((const int32_t *)(numbers + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vnum, (int32_t)1, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vnum, (int32_t)2, vl);

        vint32m1_t voddbit = __riscv_vand_vx_i32m1(vnum, (int32_t)1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(voddbit, (int32_t)0, vl);

        vbool32_t m_cand =
            __riscv_vmand_mm_b32(m_gt1, __riscv_vmor_mm_b32(m_eq2, m_odd, vl),
                                 vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vzero, vone, m_cand, vl);

        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflag, vl);

        i += (int)vl;
    }
}
