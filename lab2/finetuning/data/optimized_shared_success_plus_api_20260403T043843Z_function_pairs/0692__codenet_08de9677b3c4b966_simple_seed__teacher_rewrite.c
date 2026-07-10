/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0692
 * Dataset record id: teacher::codenet_08de9677b3c4b966_simple_seed::grounded_direct_v1
 * sample_id: codenet_08de9677b3c4b966_simple_seed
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
int parse_simple_value(const char *str, const char tab[4]) {
    int res = 0;
    int st = 1;
    for (int i = 0; str[i] != '\0'; ++i) {
        if (str[i] >= '0' && str[i] <= '9') {
            st = str[i] - '0';
        } else {
            int p = 1;
            for (int d = 3; d >= 0; --d) {
                if (str[i] == tab[d]) {
                    break;
                }
                p *= 10;
            }
            res += p * st;
            st = 1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_simple_value(const char *str, const char tab[4])
{
    int res = 0;
    int st = 1;

    int32_t term_buf[256];
    int term_count = 0;

    for (int i = 0; str[i] != '\0'; ++i) {
        char c = str[i];
        if (c >= '0' && c <= '9') {
            st = (int)(c - '0');
        } else {
            int p = 1;
            if (c != tab[3]) {
                p *= 10;
                if (c != tab[2]) {
                    p *= 10;
                    if (c != tab[1]) {
                        p *= 10;
                        if (c != tab[0]) {
                            p *= 10;
                        }
                    }
                }
            }

            term_buf[term_count++] = (int32_t)(p * st);
            st = 1;

            if (term_count == (int)(sizeof(term_buf) / sizeof(term_buf[0]))) {
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)term_count);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int j = 0; j < term_count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(term_count - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1(term_buf + j, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    j += (int)vl;
                }

                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                res += (int)__riscv_vmv_x_s_i32m1_i32(red);
                term_count = 0;
            }
        }
    }

    if (term_count > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)term_count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 0; j < term_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(term_count - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(term_buf + j, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            j += (int)vl;
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        res += (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    return res;
}
