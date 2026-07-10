/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4058
 * Dataset record id: teacher::codenet_9c477971a196b76f_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c477971a196b76f_simple_seed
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
int build_digits(int num, int *digits, int max_len)
{
    int len = 0;
    int n = num;

    for (; n != 0 && len < max_len; n /= 10) {
        digits[len++] = n % 10;
    }

    for (int i = 0; i < len / 2; ++i) {
        int tmp = digits[i];
        digits[i] = digits[len - 1 - i];
        digits[len - 1 - i] = tmp;
    }

    const char *keta = "ixcm";
    (void)keta;

    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_digits(int num, int *digits, int max_len)
{
    const char *keta = "ixcm";
    (void)keta;

    if (max_len <= 0 || num == 0) {
        return 0;
    }

    int len = 0;
    int n = num;

    int32_t n_values[11];
    n_values[0] = (int32_t)n;

    while (n != 0 && len < max_len) {
        int next = n / 10;
        n_values[len + 1] = (int32_t)next;
        n = next;
        len++;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)(n_values + i), vl);
        vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(n_values + i + 1), vl);
        vint32m1_t vneg10next = __riscv_vmul_vx_i32m1(vnext, (int32_t)-10, vl);
        vint32m1_t vdigit = __riscv_vadd_vv_i32m1(vn, vneg10next, vl);
        __riscv_vse32_v_i32m1((int32_t *)(digits + i), vdigit, vl);
        i += (int)vl;
    }

    for (int i = 0; i < len / 2; ++i) {
        int tmp = digits[i];
        digits[i] = digits[len - 1 - i];
        digits[len - 1 - i] = tmp;
    }

    return len;
}
