/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5773
 * Dataset record id: teacher::codenet_ef58d14f91537c7b_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef58d14f91537c7b_simple_seed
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
int prime(int l, int r, const unsigned char *is_prime) {
    int ret = 0;
    for (int i = l + 1; i <= r; ++i) {
        ret += is_prime[i] != 0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime(int l, int r, const unsigned char *is_prime)
{
    int i = l + 1;
    if (i > r) return 0;

    size_t n = (size_t)(r - i + 1);
    const uint8_t *p = (const uint8_t *)(is_prime + (size_t)i);

    size_t vl = __riscv_vsetvl_e8m1(n);
    vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1((uint32_t)0, 1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4((uint32_t)0, vl);

    size_t idx = 0;
    for (; idx + vl <= n; idx += vl) {
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + idx, vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
        vuint8m1_t vone = __riscv_vmerge_vxm_u8m1(vzero8, (uint8_t)1, m, vl);
        vuint32m4_t v32 = __riscv_vzext_vf4_u32m4(vone, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, v32, vl);
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vl);
    uint32_t ret = __riscv_vmv_x_s_u32m1_u32(vred);

    for (; idx < n; ++idx) {
        ret += (p[idx] != 0);
    }

    return (int)ret;
}
