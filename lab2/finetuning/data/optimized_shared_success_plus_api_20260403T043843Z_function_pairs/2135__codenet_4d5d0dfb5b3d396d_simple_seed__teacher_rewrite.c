/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2135
 * Dataset record id: teacher::codenet_4d5d0dfb5b3d396d_simple_seed::grounded_direct_v1
 * sample_id: codenet_4d5d0dfb5b3d396d_simple_seed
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
int classify_prime_candidates(const int *nums, int *flags, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        int num = nums[i];
        int is_two = (num == 2);
        int gt_two = (num > 2);
        int is_odd = (num & 1);
        int prime = is_two | (gt_two & is_odd);
        flags[i] = prime;
        count += prime;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_prime_candidates(const int *nums, int *flags, int n)
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vnum = __riscv_vle32_v_i32m1((const int32_t *)(nums + i), vl);

        vbool32_t m_is_two = __riscv_vmseq_vx_i32m1_b32(vnum, 2, vl);
        vbool32_t m_gt_two = __riscv_vmsgt_vx_i32m1_b32(vnum, 2, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vnum, 1, vl);
        vbool32_t m_is_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);

        vbool32_t m_gt_two_and_odd = __riscv_vmand_mm_b32(m_gt_two, m_is_odd, vl);
        vbool32_t m_prime = __riscv_vmor_mm_b32(m_is_two, m_gt_two_and_odd, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime, vl);

        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, vflags, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
