/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5911
 * Dataset record id: teacher::codenet_fb351766d9bf9dc1_simple_seed::grounded_direct_v1
 * sample_id: codenet_fb351766d9bf9dc1_simple_seed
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
int eval_weighted_xi(const char *s) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int bias = 1;
        char c = s[i];
        if (c >= '0' && c <= '9' && s[i + 1] != '\0') {
            bias = c - '0';
            ++i;
            c = s[i];
        }
        if (c == 'x') {
            ret += bias * 10;
        } else if (c == 'i') {
            ret += bias;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eval_weighted_xi(const char *s)
{
    int32_t contrib_buf[256];
    int buf_count = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)256);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; s[i] != '\0'; ++i) {
        int bias = 1;
        char c = s[i];

        if (c >= '0' && c <= '9' && s[i + 1] != '\0') {
            bias = (int)(c - '0');
            ++i;
            c = s[i];
        }

        int add = 0;
        if (c == 'x') {
            add = bias * 10;
        } else if (c == 'i') {
            add = bias;
        }

        contrib_buf[buf_count++] = (int32_t)add;

        if (buf_count == 256) {
            for (int j = 0; j < buf_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_buf + j), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                j += (int)vl;
            }
            buf_count = 0;
        }
    }

    if (buf_count != 0) {
        for (int j = 0; j < buf_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_buf + j), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&sum, vred, vl1);
    return (int)sum;
}
