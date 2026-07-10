/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3367
 * Dataset record id: teacher::codenet_80257e3130036897_simple_seed::grounded_direct_v1
 * sample_id: codenet_80257e3130036897_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int calc_column_best_total(const int *yotei, const unsigned char *senbei, int r, int c) {
    int res = 0;
    for (int j = 0; j < c; ++j) {
        int mismatch = 0;
        for (int i = 0; i < r; ++i) {
            int bit = *(senbei + i * c + j) ? 1 : 0;
            mismatch += (bit != (yotei[i] != 0));
        }
        res += (mismatch > r - mismatch) ? mismatch : (r - mismatch);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc_column_best_total(const int *yotei, const unsigned char *senbei, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    size_t vl = __riscv_vsetvl_e64m1((size_t)r);

    uint8_t y01_pad[(size_t)r + vl];
    int count_y1 = 0;
    for (int i = 0; i < r; ++i) {
        uint8_t v = (yotei[i] != 0) ? 1u : 0u;
        y01_pad[i] = v;
        count_y1 += (int)v;
    }
    for (size_t i = (size_t)r; i < (size_t)r + vl; ++i) {
        y01_pad[i] = 0;
    }

    const vuint8mf8_t vzero_u8 = __riscv_vmv_v_x_u8mf8(0, vl);
    const vuint64m1_t vzero_u64 = __riscv_vmv_v_x_u64m1(0, vl);
    const vuint64m1_t vidx = __riscv_vid_v_u64m1(vl);

    int res = 0;

    for (int j = 0; j < c; ++j) {
        vuint64m1_t vacc_bits = vzero_u64;
        vuint64m1_t vacc_and = vzero_u64;

        for (size_t off = 0; off < (size_t)r; off += vl) {
            size_t rem = (size_t)r - off;
            vbool64_t m_valid = __riscv_vmsltu_vx_u64m1_b64(vidx, rem, vl);

            const vuint8mf8_t vy =
                __riscv_vle8_v_u8mf8((const uint8_t *)(y01_pad + off), vl);
            const unsigned char *base = senbei + off * (size_t)c + (size_t)j;
            const vuint8mf8_t vsen = __riscv_vlse8_v_u8mf8_mu(
                m_valid, vzero_u8, (const uint8_t *)base, (ptrdiff_t)c, vl);

            const vbool64_t m_bit = __riscv_vmsne_vx_u8mf8_b64(vsen, 0, vl);
            const vbool64_t m_y = __riscv_vmsne_vx_u8mf8_b64(vy, 0, vl);
            const vbool64_t m_and = __riscv_vmand_mm_b64(m_bit, m_y, vl);

            vacc_bits = __riscv_vadd_vx_u64m1_m(m_bit, vacc_bits, 1, vl);
            vacc_and = __riscv_vadd_vx_u64m1_m(m_and, vacc_and, 1, vl);
        }

        uint64_t total_bit = __riscv_vmv_x_s_u64m1_u64(
            __riscv_vredsum_vs_u64m1_u64m1(vacc_bits, vzero_u64, vl));
        uint64_t bit_y1 = __riscv_vmv_x_s_u64m1_u64(
            __riscv_vredsum_vs_u64m1_u64m1(vacc_and, vzero_u64, vl));

        int mismatch = (int)total_bit + count_y1 - ((int)bit_y1 << 1);
        int other = r - mismatch;
        res += (mismatch > other) ? mismatch : other;
    }

    return res;
}
