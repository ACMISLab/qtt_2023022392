/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4675
 * Dataset record id: teacher::codenet_b516c74d538822ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_b516c74d538822ec_simple_seed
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
int sen(const int *ca, int n, int tmp) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        ans += (ca[i] == tmp);
    }
    return ans == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sen(const int *ca, int n, int tmp)
{
    if (n <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    size_t i = 0;
    size_t n_u = (size_t)n;
    for (; i + vlmax <= n_u; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ca + i), vlmax);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, tmp, vlmax);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vlmax);
    }

    size_t rem = n_u - i;
    if (rem) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t tail = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(tail, (const int32_t *)(ca + i), vlmax);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, tmp, vlmax);
        m = __riscv_vmand_mm_b32(m, tail, vlmax);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vlmax);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int matches = __riscv_vmv_x_s_i32m1_i32(vsum);
    return matches == 0;
}
