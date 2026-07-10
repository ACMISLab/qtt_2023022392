/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0689
 * Dataset record id: teacher::codenet_08b06eb429077bb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_08b06eb429077bb5_simple_seed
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
void simple_seed(const char *s, char *ret, int n) {
    int i = 0;
    while (i < n) {
        int a = s[i] - '0';
        int b = s[n - 1 - i] - '0';
        ret[i] = (char)('0' + ((b - a + 10) % 10));
        ++i;
    }
    ret[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const char *s, char *ret, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        const uint8_t *ap = (const uint8_t *)(s + i);
        const uint8_t *bp = (const uint8_t *)(s + (n - 1 - i));

        vuint8m1_t va = __riscv_vle8_v_u8m1(ap, vl);
        vuint8m1_t vb = __riscv_vlse8_v_u8m1(bp, (ptrdiff_t)-1, vl);

        va = __riscv_vsub_vx_u8m1(va, (uint8_t)'0', vl);
        vb = __riscv_vsub_vx_u8m1(vb, (uint8_t)'0', vl);

        vuint8m1_t vx = __riscv_vadd_vx_u8m1(vb, (uint8_t)10, vl);
        vx = __riscv_vsub_vv_u8m1(vx, va, vl);

        vuint8m1_t vx_m10 = __riscv_vsub_vx_u8m1(vx, (uint8_t)10, vl);
        vbool8_t ge10 = __riscv_vmsgeu_vx_u8m1_b8(vx, (uint8_t)10, vl);
        vx = __riscv_vmerge_vvm_u8m1(vx, vx_m10, ge10, vl);

        vx = __riscv_vadd_vx_u8m1(vx, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)(ret + i), vx, vl);

        i += (int)vl;
    }
    ret[n] = '\0';
}
