/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6678
 * Dataset record id: teacher::codenet_1f320a131b7ab65b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1f320a131b7ab65b_simple_seed
 * split: val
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
void encode(int a, char *ret) {
    const char *d = "mcxi";
    int div = 1000;
    int i = 0;
    int p = 0;

    while (i < 4) {
        int digit = a / div;
        if (digit != 0) {
            if (digit != 1) {
                ret[p++] = (char)('0' + digit);
            }
            ret[p++] = d[i];
        }
        a %= div;
        div /= 10;
        ++i;
    }
    ret[p] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void encode(int a, char *ret)
{
    const unsigned char sym[4] = { (unsigned char)'m', (unsigned char)'c', (unsigned char)'x', (unsigned char)'i' };
    unsigned char tmp[8];
    unsigned char flags[8];
    int div = 1000;
    int p = 0;

    for (int i = 0; i < 4; ++i) {
        int digit = a / div;
        int emit_sym = (digit != 0);
        int emit_digit = (digit != 0 && digit != 1);
        tmp[2 * i] = (unsigned char)((int)'0' + digit);
        tmp[2 * i + 1] = sym[i];
        flags[2 * i] = (unsigned char)emit_digit;
        flags[2 * i + 1] = (unsigned char)emit_sym;
        p += emit_digit + emit_sym;
        a %= div;
        div /= 10;
    }

    const size_t vl8 = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vtmp = __riscv_vle8_v_u8m1((const unsigned char *)tmp, vl8);
    vuint8m1_t vflags = __riscv_vle8_v_u8m1((const unsigned char *)flags, vl8);
    vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vflags, 0, vl8);
    vuint8m1_t packed = __riscv_vcompress_vm_u8m1(vtmp, m, vl8);

    if (p) {
        const size_t vlp = __riscv_vsetvl_e8m1((size_t)p);
        __riscv_vse8_v_u8m1((unsigned char *)ret, packed, vlp);
    }
    ret[p] = '\0';
}
