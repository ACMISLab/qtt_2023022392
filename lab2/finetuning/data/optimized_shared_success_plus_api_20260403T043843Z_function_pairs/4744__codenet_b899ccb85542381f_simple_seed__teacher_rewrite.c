/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4744
 * Dataset record id: teacher::codenet_b899ccb85542381f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b899ccb85542381f_simple_seed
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
int inv_func(int x, const char imp[1001], char *res) {
    int k = 1000;
    int pos = 0;
    while (x > 0) {
        int d = x / k;
        if (d != 0) {
            if (d == 1) {
                res[pos++] = imp[k];
            } else {
                res[pos++] = (char)('0' + d);
                res[pos++] = imp[k];
            }
        }
        x -= d * k;
        k /= 10;
    }
    res[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int inv_func(int x, const char imp[1001], char *res)
{
    if (x <= 0) {
        res[0] = '\0';
        return 0;
    }

    int t = x;
    int d1000 = t / 1000;
    t -= d1000 * 1000;
    int d100 = t / 100;
    t -= d100 * 100;
    int d10 = t / 10;
    t -= d10 * 10;
    int d1 = t;

    uint8_t chars[8];
    uint8_t keep_flags[8];

    chars[0] = (uint8_t)((d1000 == 1) ? (uint8_t)imp[1000] : (uint8_t)('0' + d1000));
    chars[1] = (uint8_t)imp[1000];
    chars[2] = (uint8_t)((d100 == 1) ? (uint8_t)imp[100] : (uint8_t)('0' + d100));
    chars[3] = (uint8_t)imp[100];
    chars[4] = (uint8_t)((d10 == 1) ? (uint8_t)imp[10] : (uint8_t)('0' + d10));
    chars[5] = (uint8_t)imp[10];
    chars[6] = (uint8_t)((d1 == 1) ? (uint8_t)imp[1] : (uint8_t)('0' + d1));
    chars[7] = (uint8_t)imp[1];

    keep_flags[0] = (uint8_t)(d1000 != 0);
    keep_flags[1] = (uint8_t)(d1000 != 0 && d1000 != 1);
    keep_flags[2] = (uint8_t)(d100 != 0);
    keep_flags[3] = (uint8_t)(d100 != 0 && d100 != 1);
    keep_flags[4] = (uint8_t)(d10 != 0);
    keep_flags[5] = (uint8_t)(d10 != 0 && d10 != 1);
    keep_flags[6] = (uint8_t)(d1 != 0);
    keep_flags[7] = (uint8_t)(d1 != 0 && d1 != 1);

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vchars = __riscv_vle8_v_u8m1(chars, vl);
    vuint8m1_t vkeep = __riscv_vle8_v_u8m1(keep_flags, vl);
    vbool8_t mask = __riscv_vmsne_vx_u8m1_b8(vkeep, 0, vl);

    size_t cnt = __riscv_vcpop_m_b8(mask, vl);
    if (cnt) {
        vuint8m1_t packed = __riscv_vcompress_vm_u8m1(vchars, mask, vl);
        size_t vl_store = __riscv_vsetvl_e8m1(cnt);
        __riscv_vse8_v_u8m1((uint8_t *)res, packed, vl_store);
    }

    res[cnt] = '\0';
    return (int)cnt;
}
