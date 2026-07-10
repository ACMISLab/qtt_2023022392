/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5761
 * Dataset record id: teacher::codenet_ed87c7042efbff90_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed87c7042efbff90_simple_seed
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
int eval_reverse_signed_numbers(const char *str, int n) {
    int res = 0;
    if (str == 0 || n <= 0) {
        return 0;
    }

    char tmp_c = str[n - 1];
    int tmp = 0;
    int place = 1;

    for (int i = n - 2; i >= 0; --i) {
        if (!(str[i] < '0' || '9' < str[i])) {
            tmp += (str[i] - '0') * place;
            place *= 10;
        } else {
            res += (tmp_c == '-') ? -tmp : tmp;
            tmp_c = str[i];
            tmp = 0;
            place = 1;
        }
    }

    res += (tmp_c == '-') ? -tmp : tmp;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eval_reverse_signed_numbers(const char *str, int n)
{
    if (str == 0 || n <= 0) {
        return 0;
    }

    char tmp_c = str[n - 1];
    int tmp = 0;
    int place = 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)256);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int res_tail = 0;

    int32_t buf[256];
    int buf_count = 0;

    for (int i = n - 2; i >= 0; --i) {
        char c = str[i];
        if (!(c < '0' || '9' < c)) {
            tmp += (c - '0') * place;
            place *= 10;
        } else {
            int val = (tmp_c == '-') ? -tmp : tmp;
            buf[buf_count++] = (int32_t)val;

            if (buf_count == 256) {
                int idx = 0;
                int vec_end = 256 - (256 % (int)vlmax);
                while (idx < vec_end) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    idx += (int)vlmax;
                }
                for (; idx < 256; ++idx) res_tail += (int)buf[idx];
                buf_count = 0;
            }

            tmp_c = c;
            tmp = 0;
            place = 1;
        }
    }

    {
        int val = (tmp_c == '-') ? -tmp : tmp;
        buf[buf_count++] = (int32_t)val;
    }

    if (buf_count != 0) {
        int idx = 0;
        int vec_end = buf_count - (buf_count % (int)vlmax);
        while (idx < vec_end) {
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            idx += (int)vlmax;
        }
        for (; idx < buf_count; ++idx) res_tail += (int)buf[idx];
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
    int32_t lane0 = 0;
    __riscv_vse32_v_i32m1(&lane0, red, 1);
    return res_tail + (int)lane0;
}
