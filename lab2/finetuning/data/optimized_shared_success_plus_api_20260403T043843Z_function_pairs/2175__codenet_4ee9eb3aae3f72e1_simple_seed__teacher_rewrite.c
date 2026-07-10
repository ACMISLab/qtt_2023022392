/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2175
 * Dataset record id: teacher::codenet_4ee9eb3aae3f72e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ee9eb3aae3f72e1_simple_seed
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
int digit_gap_from_sorted(const char *sa, int n, int l) {
    int amin = 0;
    int amax = 0;
    int i;
    int padded_len;
    if (n < 0) n = 0;
    padded_len = l > n ? l : n;
    for (i = 0; i < n; ++i) {
        amin = amin * 10 + (sa[i] - '0');
        amax = amax * 10 + (sa[n - 1 - i] - '0');
    }
    for (i = n; i < padded_len; ++i) {
        amax *= 10;
    }
    return amax - amin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_gap_from_sorted(const char *sa, int n, int l)
{
    if (n < 0) n = 0;
    int padded_len = l > n ? l : n;
    int pad = padded_len - n;
    if (n <= 0) {
        return 0;
    }

    uint64_t *pow_low = (uint64_t *)__builtin_alloca((size_t)n * sizeof(uint64_t));
    uint64_t *pow_high = (uint64_t *)__builtin_alloca((size_t)n * sizeof(uint64_t));

    uint64_t p = 1;
    for (int k = 0; k < pad; k++) {
        p *= 10;
    }
    for (int i = 0; i < n; i++) {
        pow_low[i] = p;
        p *= 10;
    }

    p = 1;
    for (int i = n - 1; i >= 0; i--) {
        pow_high[i] = p;
        p *= 10;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vuint64m2_t vacc_low = __riscv_vmv_v_x_u64m2(0, vlmax);
    vuint64m2_t vacc_high = __riscv_vmv_v_x_u64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8mf4((size_t)(n - i));

        vuint8mf4_t vch = __riscv_vle8_v_u8mf4((const uint8_t *)(sa + i), vl);
        vch = __riscv_vsub_vx_u8mf4(vch, (uint8_t)'0', vl);
        vuint32m1_t vdig32 = __riscv_vzext_vf4_u32m1(vch, vl);
        vuint64m2_t vdig64 = __riscv_vzext_vf2_u64m2(vdig32, vl);

        vuint64m2_t vp_low = __riscv_vle64_v_u64m2(pow_low + i, vl);
        vuint64m2_t vp_high = __riscv_vle64_v_u64m2(pow_high + i, vl);

        vuint64m2_t vprod_low = __riscv_vmul_vv_u64m2(vdig64, vp_low, vl);
        vuint64m2_t vprod_high = __riscv_vmul_vv_u64m2(vdig64, vp_high, vl);
        vacc_low = __riscv_vadd_vv_u64m2(vacc_low, vprod_low, vl);
        vacc_high = __riscv_vadd_vv_u64m2(vacc_high, vprod_high, vl);

        i += (int)vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    uint64_t amax =
        __riscv_vmv_x_s_u64m1_u64(__riscv_vredsum_vs_u64m2_u64m1(vacc_low, vzero, vlmax));
    uint64_t amin =
        __riscv_vmv_x_s_u64m1_u64(__riscv_vredsum_vs_u64m2_u64m1(vacc_high, vzero, vlmax));

    return (int)((int64_t)amax - (int64_t)amin);
}
