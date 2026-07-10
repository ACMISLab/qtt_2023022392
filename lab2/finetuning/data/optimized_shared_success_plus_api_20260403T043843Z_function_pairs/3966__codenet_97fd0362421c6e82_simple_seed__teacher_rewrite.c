/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3966
 * Dataset record id: teacher::codenet_97fd0362421c6e82_simple_seed::grounded_direct_v1
 * sample_id: codenet_97fd0362421c6e82_simple_seed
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
int simple_hash_base26(const char *restrict str, unsigned int len, int hash_size) {
    int n = 0;
    int pow = 1;
    for (unsigned int i = 0; i < len; ++i) {
        n += (pow * ((int)str[i] - 'a')) % hash_size;
        pow *= 26;
        pow %= hash_size;
    }
    return n % hash_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_hash_base26(const char *restrict str, unsigned int len, int hash_size)
{
    int sum_tail = 0;
    int pow = 1;

    if (len < 2) {
        for (unsigned int i = 0; i < len; ++i) {
            sum_tail += (pow * ((int)str[i] - (int)'a')) % hash_size;
            pow = (pow * 26) % hash_size;
        }
        return sum_tail % hash_size;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)len);
    if (vl < 2) {
        for (unsigned int i = 0; i < len; ++i) {
            sum_tail += (pow * ((int)str[i] - (int)'a')) % hash_size;
            pow = (pow * 26) % hash_size;
        }
        return sum_tail % hash_size;
    }

    int32_t pow_base_tbl[vl];
    int pow_step = 1;
    for (size_t lane = 0; lane < vl; ++lane) {
        pow_base_tbl[lane] = (int32_t)pow_step;
        pow_step = (int)((long long)pow_step * 26LL % (long long)hash_size);
    }
    const int pow_block_mul = pow_step;

    const vint32m1_t vpow_base = __riscv_vle32_v_i32m1(pow_base_tbl, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    unsigned int i = 0;
    for (; i + (unsigned int)vl <= len; i += (unsigned int)vl) {
        const vint8mf4_t vch = __riscv_vle8_v_i8mf4((const int8_t *)(str + i), vl);
        const vint16mf2_t vch16 = __riscv_vwadd_vx_i16mf2(vch, 0, vl);
        const vint32m1_t vch32 = __riscv_vwadd_vx_i32m1(vch16, 0, vl);
        const vint32m1_t vval = __riscv_vsub_vx_i32m1(vch32, (int32_t)'a', vl);

        vint32m1_t vpowv = __riscv_vmul_vx_i32m1(vpow_base, (int32_t)pow, vl);
        vpowv = __riscv_vrem_vx_i32m1(vpowv, (int32_t)hash_size, vl);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vpowv, vval, vl);
        vint32m1_t vterm = __riscv_vrem_vx_i32m1(vprod, (int32_t)hash_size, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);

        pow = (int)((long long)pow * (long long)pow_block_mul % (long long)hash_size);
    }

    for (; i < len; ++i) {
        sum_tail += (pow * ((int)str[i] - (int)'a')) % hash_size;
        pow = (pow * 26) % hash_size;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t red_out[1];
    __riscv_vse32_v_i32m1(red_out, vred, 1);

    return (red_out[0] + sum_tail) % hash_size;
}
