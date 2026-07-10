/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2767
 * Dataset record id: teacher::codenet_66302ee27f6b496d_simple_seed::grounded_direct_v1
 * sample_id: codenet_66302ee27f6b496d_simple_seed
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
int minval(const char *restrict s) {
    int ans = 0;
    for (int d = 0; d <= 9; ++d) {
        for (int i = 0; s[i] != '\0'; ++i) {
            int v = s[i] - '0';
            ans = (v == d) ? (ans * 10 + v) : ans;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int minval(const char *restrict s) {
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    if (n == 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e16m2((size_t)n);
    vuint16m2_t cnt0 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt1 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt2 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt3 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt4 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt5 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt6 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt7 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt8 = __riscv_vmv_v_x_u16m2(0, vlmax);
    vuint16m2_t cnt9 = __riscv_vmv_v_x_u16m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vb = __riscv_vle8_v_u8m1((const uint8_t *)s + (size_t)i, vl);

        vbool8_t m;
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'0', vl);
        cnt0 = __riscv_vadd_vx_u16m2_m(m, cnt0, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'1', vl);
        cnt1 = __riscv_vadd_vx_u16m2_m(m, cnt1, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'2', vl);
        cnt2 = __riscv_vadd_vx_u16m2_m(m, cnt2, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'3', vl);
        cnt3 = __riscv_vadd_vx_u16m2_m(m, cnt3, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'4', vl);
        cnt4 = __riscv_vadd_vx_u16m2_m(m, cnt4, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'5', vl);
        cnt5 = __riscv_vadd_vx_u16m2_m(m, cnt5, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'6', vl);
        cnt6 = __riscv_vadd_vx_u16m2_m(m, cnt6, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'7', vl);
        cnt7 = __riscv_vadd_vx_u16m2_m(m, cnt7, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'8', vl);
        cnt8 = __riscv_vadd_vx_u16m2_m(m, cnt8, 1, vl);
        m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'9', vl);
        cnt9 = __riscv_vadd_vx_u16m2_m(m, cnt9, 1, vl);

        i += (int)vl;
    }

    vuint16m1_t v0 = __riscv_vmv_v_x_u16m1(0, vlmax);
    uint16_t c0 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt0, v0, vlmax));
    uint16_t c1 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt1, v0, vlmax));
    uint16_t c2 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt2, v0, vlmax));
    uint16_t c3 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt3, v0, vlmax));
    uint16_t c4 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt4, v0, vlmax));
    uint16_t c5 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt5, v0, vlmax));
    uint16_t c6 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt6, v0, vlmax));
    uint16_t c7 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt7, v0, vlmax));
    uint16_t c8 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt8, v0, vlmax));
    uint16_t c9 = __riscv_vmv_x_s_u16m1_u16(__riscv_vredsum_vs_u16m2_u16m1(cnt9, v0, vlmax));

    int ans = 0;
    for (uint16_t k = 0; k < c0; ++k) ans = ans * 10 + 0;
    for (uint16_t k = 0; k < c1; ++k) ans = ans * 10 + 1;
    for (uint16_t k = 0; k < c2; ++k) ans = ans * 10 + 2;
    for (uint16_t k = 0; k < c3; ++k) ans = ans * 10 + 3;
    for (uint16_t k = 0; k < c4; ++k) ans = ans * 10 + 4;
    for (uint16_t k = 0; k < c5; ++k) ans = ans * 10 + 5;
    for (uint16_t k = 0; k < c6; ++k) ans = ans * 10 + 6;
    for (uint16_t k = 0; k < c7; ++k) ans = ans * 10 + 7;
    for (uint16_t k = 0; k < c8; ++k) ans = ans * 10 + 8;
    for (uint16_t k = 0; k < c9; ++k) ans = ans * 10 + 9;
    return ans;
}
