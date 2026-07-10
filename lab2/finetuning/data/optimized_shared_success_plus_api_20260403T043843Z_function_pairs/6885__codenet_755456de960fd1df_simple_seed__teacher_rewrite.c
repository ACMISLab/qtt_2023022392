/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6885
 * Dataset record id: teacher::codenet_755456de960fd1df_simple_seed::grounded_direct_v1
 * sample_id: codenet_755456de960fd1df_simple_seed
 * split: val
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
int isPrime(int n, const int *divisors, int count) {
    int prime = n >= 2;
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        prime = prime && (d <= 1 || d * d > n || (n % d) != 0);
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(int n, const int *divisors, int count)
{
    int prime = (n >= 2);
    if (!prime || count <= 0) {
        return prime;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vbad_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int i = 0; i < count; i += (int)vlmax) {
        int remaining = count - i;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vd = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(divisors + i), vlmax);

        vbool32_t m_le1 = __riscv_vmsle_vx_i32m1_b32(vd, 1, vlmax);
        vint32m1_t vd_safe = __riscv_vmerge_vxm_i32m1(vd, 1, m_le1, vlmax);

        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vd_safe, vlmax);
        vint32m1_t vd2 = __riscv_vmul_vv_i32m1(vd, vd, vlmax);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vlmax);
        vbool32_t m_d2le = __riscv_vmsle_vx_i32m1_b32(vd2, (int32_t)n, vlmax);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax);

        vint32m1_t f_active = __riscv_vmerge_vxm_i32m1(vzero, 1, m_active, vlmax);
        vint32m1_t f_gt1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt1, vlmax);
        vint32m1_t f_d2le = __riscv_vmerge_vxm_i32m1(vzero, 1, m_d2le, vlmax);
        vint32m1_t f_rem0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_rem0, vlmax);

        vint32m1_t f_tmp = __riscv_vmul_vv_i32m1(f_active, f_gt1, vlmax);
        f_tmp = __riscv_vmul_vv_i32m1(f_tmp, f_d2le, vlmax);
        vint32m1_t f_bad = __riscv_vmul_vv_i32m1(f_tmp, f_rem0, vlmax);

        vbad_acc = __riscv_vor_vv_i32m1(vbad_acc, f_bad, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vbad_acc, vacc, vlmax);

    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vsum, vl1);

    if (sum != 0) {
        prime = 0;
    }

    return prime;
}
