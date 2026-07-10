/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1558
 * Dataset record id: teacher::codenet_37a6aa77fc3d2795_simple_seed::grounded_direct_v1
 * sample_id: codenet_37a6aa77fc3d2795_simple_seed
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
int enc(int x, char *out) {
    int i;
    int pos = 0;
    int divisor = 1000;

    x %= 10000;
    for (i = 3; i >= 0; --i) {
        int coef = x / divisor;
        x %= divisor;

        if (coef >= 2) {
            out[pos++] = (char)('0' + coef);
        }
        if (coef != 0) {
            out[pos++] = "ixcm"[i];
        }

        divisor /= 10;
    }

    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enc(int x, char *out)
{
    x %= 10000;

    int coef3 = x / 1000;
    x %= 1000;
    int coef2 = x / 100;
    x %= 100;
    int coef1 = x / 10;
    x %= 10;
    int coef0 = x;

    uint8_t chars[8];
    uint8_t keep_flags[8];

    chars[0] = (uint8_t)('0' + coef3);
    chars[1] = (uint8_t)'m';
    chars[2] = (uint8_t)('0' + coef2);
    chars[3] = (uint8_t)'c';
    chars[4] = (uint8_t)('0' + coef1);
    chars[5] = (uint8_t)'x';
    chars[6] = (uint8_t)('0' + coef0);
    chars[7] = (uint8_t)'i';

    keep_flags[0] = (uint8_t)(coef3 >= 2);
    keep_flags[1] = (uint8_t)(coef3 != 0);
    keep_flags[2] = (uint8_t)(coef2 >= 2);
    keep_flags[3] = (uint8_t)(coef2 != 0);
    keep_flags[4] = (uint8_t)(coef1 >= 2);
    keep_flags[5] = (uint8_t)(coef1 != 0);
    keep_flags[6] = (uint8_t)(coef0 >= 2);
    keep_flags[7] = (uint8_t)(coef0 != 0);

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vchars = __riscv_vle8_v_u8m1(chars, vl);
    vuint8m1_t vkeep = __riscv_vle8_v_u8m1(keep_flags, vl);
    vbool8_t mask = __riscv_vmsne_vx_u8m1_b8(vkeep, 0, vl);
    size_t cnt = __riscv_vcpop_m_b8(mask, vl);

    if (cnt) {
        vuint8m1_t packed = __riscv_vcompress_vm_u8m1(vchars, mask, vl);
        size_t vl_store = __riscv_vsetvl_e8m1(cnt);
        __riscv_vse8_v_u8m1((uint8_t *)out, packed, vl_store);
    }

    out[cnt] = '\0';
    return (int)cnt;
}
