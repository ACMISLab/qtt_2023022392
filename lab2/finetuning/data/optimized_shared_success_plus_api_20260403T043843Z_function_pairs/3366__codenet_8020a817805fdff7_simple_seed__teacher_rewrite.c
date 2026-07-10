/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3366
 * Dataset record id: teacher::codenet_8020a817805fdff7_simple_seed::grounded_direct_v1
 * sample_id: codenet_8020a817805fdff7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int cal(const char *restrict change, int len) {
    int ret = 0;
    int x = 1;
    for (int i = len - 1; i >= 0; --i) {
        ret += x * (change[i] - '0');
        x *= 10;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cal(const char *restrict change, int len)
{
    if (len <= 0) return 0;

    size_t vl = __riscv_vsetvl_e64m1((size_t)len);

    uint64_t pow10_lane[vl];
    pow10_lane[0] = 1;
    for (size_t i = 1; i < vl; ++i) {
        pow10_lane[i] = pow10_lane[i - 1] * 10u;
    }
    const uint64_t pow10_vl = pow10_lane[vl - 1] * 10u;

    vuint64m1_t v_pow10 = __riscv_vle64_v_u64m1(pow10_lane, vl);
    vuint64m1_t v_acc = __riscv_vmv_v_x_u64m1(0, vl);
    vuint8mf8_t v_merge0 = __riscv_vmv_v_x_u8mf8((uint8_t)'0', vl);
    vuint64m1_t v_idx = __riscv_vid_v_u64m1(vl);

    uint64_t base_pow = 1;
    for (size_t off = 0; off < (size_t)len; off += vl) {
        size_t rem = (size_t)len - off;
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(v_idx, rem, vl);
        const uint8_t *base = (const uint8_t *)(change + ((size_t)len - 1 - off));

        vuint8mf8_t v_chr =
            __riscv_vlse8_v_u8mf8_mu(m, v_merge0, base, -(ptrdiff_t)1, vl);
        vuint8mf8_t v_dig_u8 = __riscv_vsub_vx_u8mf8(v_chr, (uint8_t)'0', vl);
        vuint64m1_t v_dig = __riscv_vzext_vf8_u64m1(v_dig_u8, vl);

        vuint64m1_t v_wt = __riscv_vmul_vx_u64m1(v_pow10, base_pow, vl);
        vuint64m1_t v_prod = __riscv_vmul_vv_u64m1(v_dig, v_wt, vl);
        v_acc = __riscv_vadd_vv_u64m1(v_acc, v_prod, vl);

        base_pow *= pow10_vl;
    }

    vuint64m1_t v_sum =
        __riscv_vredsum_vs_u64m1_u64m1(v_acc, __riscv_vmv_v_x_u64m1(0, vl), vl);
    return (int)__riscv_vmv_x_s_u64m1_u64(v_sum);
}
