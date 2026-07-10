/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2703
 * Dataset record id: teacher::codenet_63e365ce7b88155f_simple_seed::grounded_direct_v1
 * sample_id: codenet_63e365ce7b88155f_simple_seed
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
int is_prime_from_divisors(int n, const int *divs, int div_count) {
    int prime = (n > 1);
    for (int i = 0; i < div_count; ++i) {
        int d = divs[i];
        int divides = (d > 1) && (d * d <= n) && (n % d == 0);
        prime = prime && !divides;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_divisors(int n, const int *divs, int div_count)
{
    int prime = (n > 1);
    if (!prime || div_count <= 0) {
        return prime;
    }

    size_t ndiv = (size_t)div_count;
    size_t vl = __riscv_vsetvl_e32m1(ndiv);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
    vint32m1_t vcount = vzero;

    const int32_t *p = (const int32_t *)divs;
    for (size_t i = 0; i < ndiv; i += vl) {
        size_t remaining = ndiv - i;
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t vd = __riscv_vle32_v_i32m1_m(mask, p + i, vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vl);
        vint32m1_t vdd = __riscv_vmul_vv_i32m1(vd, vd, vl);
        vbool32_t m_sq_le_n = __riscv_vmsle_vx_i32m1_b32(vdd, n, vl);
        vbool32_t m_cond = __riscv_vmand_mm_b32(mask, __riscv_vmand_mm_b32(m_gt1, m_sq_le_n, vl), vl);

        vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_cond, vn, vd, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_divides = __riscv_vmand_mm_b32(m_cond, m_rem0, vl);

        vcount = __riscv_vadd_vx_i32m1_m(m_divides, vcount, 1, vl);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, red, 1);
    return total == 0;
}
