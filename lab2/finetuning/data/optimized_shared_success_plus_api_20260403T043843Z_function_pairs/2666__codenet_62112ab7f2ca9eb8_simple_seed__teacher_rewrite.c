/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2666
 * Dataset record id: teacher::codenet_62112ab7f2ca9eb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_62112ab7f2ca9eb8_simple_seed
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
int is_prime_from_candidates(int n, const int *candidates, int candidate_count) {
    if (n <= 1) return 0;
    int is_prime = 1;
    for (int i = 0; i < candidate_count; ++i) {
        int d = candidates[i];
        int hit = (d > 1) && (n % d == 0);
        is_prime = is_prime && !hit;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_candidates(int n, const int *candidates, int candidate_count)
{
    if (n <= 1) return 0;

    const int safe_div = (n == 2147483647) ? 2147483646 : (n + 1);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < candidate_count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(candidate_count - i));

        const vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(candidates + i), vl);
        const vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vl);
        const vint32m1_t vd_safe = __riscv_vmerge_vxm_i32m1(vd, safe_div, m_gt1, vl);

        const vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        const vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vd_safe, vl);
        const vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vone, 0, m_hit, vl);
        vhit_acc = __riscv_vor_vv_i32m1(vhit_acc, vhit, vl);

        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, vzero, vlmax);
    const int any_hit = __riscv_vmv_x_s_i32m1_i32(vsum);
    return any_hit == 0;
}
