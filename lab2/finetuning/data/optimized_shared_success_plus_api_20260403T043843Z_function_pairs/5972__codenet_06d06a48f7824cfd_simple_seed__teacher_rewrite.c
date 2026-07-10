/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5972
 * Dataset record id: teacher::codenet_06d06a48f7824cfd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_06d06a48f7824cfd_simple_seed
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
int map_digits_and_count_zero(const char *x, int *out, int n) {
    int i = 0;
    int zero_count = 0;
    while (i < n) {
        char c = x[i];
        int is_digit = (c >= '0' && c <= '9');
        out[i] = is_digit ? (c - '0') : 0;
        zero_count += (c == '0');
        i++;
    }
    return zero_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int map_digits_and_count_zero(const char *x, int *out, int n)
{
    if (n <= 0) return 0;

    const uint8_t *p = (const uint8_t *)x;
    uint32_t *out_u32 = (uint32_t *)out;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + (size_t)i, vl);
        vuint8m1_t vd = __riscv_vsub_vx_u8m1(vc, (uint8_t)'0', vl);
        vbool8_t mdig = __riscv_vmsleu_vx_u8m1_b8(vd, 9u, vl);

        vuint32m4_t vd_u32 = __riscv_vzext_vf4_u32m4(vd, vl);
        vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0u, vl);
        vuint32m4_t vout = __riscv_vmerge_vvm_u32m4(vzero, vd_u32, mdig, vl);
        __riscv_vse32_v_u32m4(out_u32 + (size_t)i, vout, vl);

        vbool8_t mzero = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'0', vl);
        vacc = __riscv_vadd_vx_u32m4_m(mzero, vacc, 1u, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m1_t vred =
        __riscv_vredsum_vs_u32m4_u32m1(vacc, __riscv_vmv_v_x_u32m1(0u, (size_t)1), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
