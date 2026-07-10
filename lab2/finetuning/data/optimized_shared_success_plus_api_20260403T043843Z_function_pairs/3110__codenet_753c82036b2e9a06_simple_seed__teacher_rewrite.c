/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3110
 * Dataset record id: teacher::codenet_753c82036b2e9a06_simple_seed::grounded_direct_v1
 * sample_id: codenet_753c82036b2e9a06_simple_seed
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
int translate(int n, char *res) {
    const char *keta = "mcxi";
    int pos = 0;
    int base = 1000;
    for (int i = 0; i < 4; ++i) {
        int c = (n / base) % 10;
        if (c > 1) {
            res[pos++] = (char)('0' + c);
            res[pos++] = keta[i];
        } else if (c == 1) {
            res[pos++] = keta[i];
        }
        base /= 10;
    }
    res[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int translate(int n, char *res)
{
    int c0 = (n / 1000) % 10;
    int c1 = (n / 100) % 10;
    int c2 = (n / 10) % 10;
    int c3 = n % 10;

    int32_t digits[4];
    digits[0] = (int32_t)c0;
    digits[1] = (int32_t)c1;
    digits[2] = (int32_t)c2;
    digits[3] = (int32_t)c3;

    int32_t digit_chars[4];
    for (size_t i = 0; i < 4; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - i));
        vint32m1_t vdigits = __riscv_vle32_v_i32m1(digits + i, vl);
        vint32m1_t vchars = __riscv_vadd_vx_i32m1(vdigits, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(digit_chars + i, vchars, vl);
        i += vl;
    }

    int32_t lens[4];
    lens[0] = (c0 > 1) ? 2 : ((c0 == 1) ? 1 : 0);
    lens[1] = (c1 > 1) ? 2 : ((c1 == 1) ? 1 : 0);
    lens[2] = (c2 > 1) ? 2 : ((c2 == 1) ? 1 : 0);
    lens[3] = (c3 > 1) ? 2 : ((c3 == 1) ? 1 : 0);

    size_t vl4 = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t vlens = __riscv_vle32_v_i32m1(lens, vl4);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl4);
    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vlens, vacc, vl4);
    int32_t total_buf[1];
    __riscv_vse32_v_i32m1(total_buf, vtotal, 1);
    int total_len = (int)total_buf[0];

    int off0 = 0;
    int off1 = off0 + (int)lens[0];
    int off2 = off1 + (int)lens[1];
    int off3 = off2 + (int)lens[2];

    if (lens[0] == 2) {
        res[off0] = (char)digit_chars[0];
        res[off0 + 1] = 'm';
    } else if (lens[0] == 1) {
        res[off0] = 'm';
    }

    if (lens[1] == 2) {
        res[off1] = (char)digit_chars[1];
        res[off1 + 1] = 'c';
    } else if (lens[1] == 1) {
        res[off1] = 'c';
    }

    if (lens[2] == 2) {
        res[off2] = (char)digit_chars[2];
        res[off2 + 1] = 'x';
    } else if (lens[2] == 1) {
        res[off2] = 'x';
    }

    if (lens[3] == 2) {
        res[off3] = (char)digit_chars[3];
        res[off3 + 1] = 'i';
    } else if (lens[3] == 1) {
        res[off3] = 'i';
    }

    res[total_len] = '\0';
    return total_len;
}
