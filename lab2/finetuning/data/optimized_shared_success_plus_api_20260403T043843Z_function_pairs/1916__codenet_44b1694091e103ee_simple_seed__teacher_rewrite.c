/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1916
 * Dataset record id: teacher::codenet_44b1694091e103ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_44b1694091e103ee_simple_seed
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
int add_encoded_num(int num1, const char *s2) {
    int num2 = 0;
    int mul_num = 1;
    int base_num = 1;

    for (int i = 0; s2[i] != '\0'; ++i) {
        if (s2[i] >= '2' && s2[i] <= '9') {
            mul_num = s2[i] - '0';
        } else {
            if (s2[i] == 'm') {
                base_num = 1000;
            } else if (s2[i] == 'c') {
                base_num = 100;
            } else if (s2[i] == 'x') {
                base_num = 10;
            } else {
                base_num = 1;
            }
            num2 += mul_num * base_num;
            mul_num = 1;
        }
    }

    return num1 + num2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int add_encoded_num(int num1, const char *s2)
{
    int mul_num = 1;
    int base_num = 1;

    size_t vl = __riscv_vsetvl_e32m1((size_t)256);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    int32_t contrib_buf[512];
    int buf_n = 0;
    const int buf_cap = 256;

    for (int i = 0;; ++i) {
        char c = s2[i];
        if (c == '\0') break;

        if (c >= '2' && c <= '9') {
            mul_num = (int)(c - '0');
        } else {
            if (c == 'm') {
                base_num = 1000;
            } else if (c == 'c') {
                base_num = 100;
            } else if (c == 'x') {
                base_num = 10;
            } else {
                base_num = 1;
            }

            contrib_buf[buf_n++] = (int32_t)(mul_num * base_num);
            mul_num = 1;

            if (buf_n == buf_cap) {
                int padded_n = buf_n;
                int rem = padded_n % (int)vl;
                if (rem) {
                    int pad = (int)vl - rem;
                    for (int k = 0; k < pad; ++k) {
                        contrib_buf[padded_n + k] = 0;
                    }
                    padded_n += pad;
                }

                for (int j = 0; j < padded_n; j += (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                }

                buf_n = 0;
            }
        }
    }

    if (buf_n) {
        int padded_n = buf_n;
        int rem = padded_n % (int)vl;
        if (rem) {
            int pad = (int)vl - rem;
            for (int k = 0; k < pad; ++k) {
                contrib_buf[padded_n + k] = 0;
            }
            padded_n += pad;
        }

        for (int j = 0; j < padded_n; j += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);

    int32_t num2 = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&num2, sumv, vl1);

    return num1 + num2;
}
