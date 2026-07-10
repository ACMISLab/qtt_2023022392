/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5735
 * Dataset record id: teacher::codenet_eb8b74f54c2dd7c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb8b74f54c2dd7c5_simple_seed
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
int isPrime(const int *input, int *composite_flag, int n) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        int k = input[i];
        int composite = (k > 3) && ((k % 2 == 0) || (k % 3 == 0));
        composite_flag[i] = composite;
        cnt += composite;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(const int *input, int *composite_flag, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);

        vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vk, 3, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vk, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vk, 3, vl);
        vbool32_t m_div3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vbool32_t m_eor3 = __riscv_vmor_mm_b32(m_even, m_div3, vl);
        vbool32_t m_comp = __riscv_vmand_mm_b32(m_gt3, m_eor3, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, m_comp, vl);
        __riscv_vse32_v_i32m1((int32_t *)(composite_flag + i), vflag, vl);

        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vflag, vl);
        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
