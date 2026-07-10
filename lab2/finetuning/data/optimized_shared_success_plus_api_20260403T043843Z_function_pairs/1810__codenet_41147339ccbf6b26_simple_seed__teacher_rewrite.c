/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1810
 * Dataset record id: teacher::codenet_41147339ccbf6b26_simple_seed::grounded_direct_v1
 * sample_id: codenet_41147339ccbf6b26_simple_seed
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
int simple_seed(const char *s, const char c[4], const int v[4]) {
    int sum = 0;
    int d = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        if ('0' <= s[i] && s[i] <= '9') {
            d = s[i] - '0';
        } else {
            for (int j = 0; j < 4; ++j) {
                if (s[i] == c[j]) {
                    sum += v[j] * d;
                    d = 1;
                    break;
                }
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *s, const char c[4], const int v[4])
{
    int32_t valtab[256];
    uint8_t matchtab[256];
    for (int i = 0; i < 256; ++i) {
        valtab[i] = 0;
        matchtab[i] = 0;
    }
    for (int j = 0; j < 4; ++j) {
        unsigned char ch = (unsigned char)c[j];
        if (!matchtab[ch]) {
            valtab[ch] = (int32_t)v[j];
            matchtab[ch] = 1;
        }
    }

    int d = 1;

    enum { BUF_N = 256 };
    int32_t buf[BUF_N];
    int cnt = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)BUF_N);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char ch = (unsigned char)s[i];
        int sch = (int)(unsigned char)s[i];
        if ('0' <= sch && sch <= '9') {
            d = sch - '0';
        } else {
            int32_t contrib = 0;
            if (matchtab[ch]) {
                contrib = valtab[ch] * (int32_t)d;
                d = 1;
            }
            buf[cnt++] = contrib;

            if (cnt == BUF_N) {
                int k = 0;
                while (k < BUF_N) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(BUF_N - k));
                    vint32m1_t vx = __riscv_vle32_v_i32m1(buf + k, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);
                    k += (int)vl;
                }
                cnt = 0;
            }
        }
    }

    if (cnt > 0) {
        int k = 0;
        while (k < cnt) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - k));
            vint32m1_t vx = __riscv_vle32_v_i32m1(buf + k, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);
            k += (int)vl;
        }
    }

    vlmax = __riscv_vsetvl_e32m1((size_t)BUF_N);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
