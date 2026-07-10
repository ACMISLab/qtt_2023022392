/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3181
 * Dataset record id: teacher::codenet_78a4c385107ae7d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_78a4c385107ae7d7_simple_seed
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
int to_int(const char *s, const int table[256]) {
    int i = 0;
    int sum = 0;
    while (s[i] != '\0') {
        int d = 1;
        if (s[i] >= '0' && s[i] <= '9') {
            d = s[i] - '0';
            ++i;
        }
        if (s[i] == '\0') {
            break;
        }
        sum += d * table[(unsigned char)s[i]];
        ++i;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_int(const char *s, const int table[256])
{
    int i = 0;
    int sum = 0;

    int32_t bucket1[128], bucket2[128], bucket3[128], bucket4[128], bucket5[128];
    int32_t bucket6[128], bucket7[128], bucket8[128], bucket9[128];
    int counts[10];
    counts[0] = 0;
    counts[1] = 0;
    counts[2] = 0;
    counts[3] = 0;
    counts[4] = 0;
    counts[5] = 0;
    counts[6] = 0;
    counts[7] = 0;
    counts[8] = 0;
    counts[9] = 0;

    int32_t *buckets[10];
    buckets[0] = (int32_t *)0;
    buckets[1] = bucket1;
    buckets[2] = bucket2;
    buckets[3] = bucket3;
    buckets[4] = bucket4;
    buckets[5] = bucket5;
    buckets[6] = bucket6;
    buckets[7] = bucket7;
    buckets[8] = bucket8;
    buckets[9] = bucket9;

    while (s[i] != '\0') {
        int d = 1;
        unsigned char c = (unsigned char)s[i];
        if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            d = (int)(c - (unsigned char)'0');
            ++i;
        }
        if (s[i] == '\0') {
            break;
        }
        c = (unsigned char)s[i];
        ++i;

        if (d != 0) {
            int idx = counts[d];
            buckets[d][idx] = (int32_t)table[c];
            counts[d] = idx + 1;

            if (counts[d] == 128) {
                int32_t *buf = buckets[d];
                const size_t vl = __riscv_vsetvl_e32m1(128);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                for (int off = 0; off < 128; off += (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(buf + off, vl);
                    if (d != 1) {
                        v = __riscv_vmul_vx_i32m1(v, (int32_t)d, vl);
                    }
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, red, 1);
                sum += (int)tmp;
                counts[d] = 0;
            }
        }
    }

    for (int d = 1; d <= 9; ++d) {
        int n = counts[d];
        if (n == 0) {
            continue;
        }
        int32_t *buf = buckets[d];
        for (int off = n; off < 128; ++off) {
            buf[off] = 0;
        }
        const size_t vl = __riscv_vsetvl_e32m1(128);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        for (int off = 0; off < 128; off += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + off, vl);
            if (d != 1) {
                v = __riscv_vmul_vx_i32m1(v, (int32_t)d, vl);
            }
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, red, 1);
        sum += (int)tmp;
    }

    return sum;
}
