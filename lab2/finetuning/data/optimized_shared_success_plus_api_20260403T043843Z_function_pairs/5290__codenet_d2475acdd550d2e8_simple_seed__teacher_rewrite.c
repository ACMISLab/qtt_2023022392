/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5290
 * Dataset record id: teacher::codenet_d2475acdd550d2e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2475acdd550d2e8_simple_seed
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
int sum_i_tokens(const char *c, int n) {
    int sum = 0;
    int top = n - 1;
    while (top >= 0) {
        char tmp = c[top];
        top--;
        int tmp2 = 1;
        if (top >= 0) {
            for (char j = '2'; j <= '9'; j++) {
                if (j == c[top]) {
                    tmp2 = (int)(j - '0');
                    top--;
                    break;
                }
            }
        }
        if (tmp == 'i') {
            sum += tmp2 * 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_i_tokens(const char *c, int n)
{
    int sum = 0;
    enum { CHUNK = 256 };
    int32_t buf[CHUNK];
    int count = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int top = n - 1;
    while (top >= 0) {
        char tmp = c[top];
        top--;

        int tmp2 = 1;
        if (top >= 0) {
            char prev = c[top];
            if (prev >= '2' && prev <= '9') {
                tmp2 = (int)(prev - '0');
                top--;
            }
        }

        buf[count++] = (tmp == 'i') ? (int32_t)tmp2 : 0;

        if (count == CHUNK) {
            vint32m1_t vacc = vzero;
            int idx = 0;
            while (idx < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vl);
                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                idx += (int)vl;
            }
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t partial = 0;
            __riscv_vse32_v_i32m1(&partial, red, 1);
            sum += (int)partial;
            count = 0;
        }
    }

    if (count != 0) {
        vint32m1_t vacc = vzero;
        int idx = 0;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
            idx += (int)vl;
        }
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, red, 1);
        sum += (int)partial;
    }

    return sum;
}
