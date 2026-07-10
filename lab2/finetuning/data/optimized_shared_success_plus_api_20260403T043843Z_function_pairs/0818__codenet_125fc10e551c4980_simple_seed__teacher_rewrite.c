/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0818
 * Dataset record id: teacher::codenet_125fc10e551c4980_simple_seed::grounded_direct_v1
 * sample_id: codenet_125fc10e551c4980_simple_seed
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
int henkan(const char *in, const int *value_map) {
    int sum = 0;
    for (int i = 0; in[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)in[i];
        if (c >= '0' && c <= '9' && in[i + 1] != '\0') {
            sum += (c - '0') * value_map[(unsigned char)in[i + 1]];
            ++i;
        } else {
            sum += value_map[c];
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int henkan(const char *in, const int *value_map)
{
    size_t n = 0;
    while (in[n] != '\0') {
        ++n;
    }

    if (n == 0) {
        return 0;
    }

    int32_t contrib[(n > 0) ? n : 1];
    size_t k = 0;

    for (size_t i = 0; i < n; ) {
        unsigned char c = (unsigned char)in[i];
        if (c >= (unsigned char)'0' && c <= (unsigned char)'9' && (i + 1) < n) {
            unsigned char c1 = (unsigned char)in[i + 1];
            contrib[k++] = (int32_t)((int)(c - (unsigned char)'0') * value_map[c1]);
            i += 2;
        } else {
            contrib[k++] = (int32_t)value_map[c];
            i += 1;
        }
    }

    if (k == 0) {
        return 0;
    }

    const size_t vl_acc = __riscv_vsetvl_e32m1(k);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    size_t idx = 0;
    while (idx < k) {
        size_t vl = __riscv_vsetvl_e32m1(k - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib + idx), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += vl;
    }

    (void)__riscv_vsetvl_e32m1(vl_acc);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);

    int32_t lane0 = 0;
    __riscv_vse32_v_i32m1(&lane0, red, (size_t)1);
    return (int)lane0;
}
