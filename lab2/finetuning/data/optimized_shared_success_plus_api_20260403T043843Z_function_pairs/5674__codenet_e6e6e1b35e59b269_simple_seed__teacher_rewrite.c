/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5674
 * Dataset record id: teacher::codenet_e6e6e1b35e59b269_simple_seed::grounded_direct_v1
 * sample_id: codenet_e6e6e1b35e59b269_simple_seed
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
int write_digits(int n, int *out) {
    int t = n;
    int count = 0;
    int i;

    if (t == 0) {
        out[0] = 0;
        return 1;
    }

    while (t != 0) {
        ++count;
        t /= 10;
    }

    t = n;
    i = count;
    while (t != 0) {
        out[i - 1] = t % 10;
        t /= 10;
        --i;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int write_digits(int n, int *out)
{
    if (n == 0) {
        out[0] = 0;
        return 1;
    }

    int count;
    if (n > 0) {
        if (n >= 1000000000) count = 10;
        else if (n >= 100000000) count = 9;
        else if (n >= 10000000) count = 8;
        else if (n >= 1000000) count = 7;
        else if (n >= 100000) count = 6;
        else if (n >= 10000) count = 5;
        else if (n >= 1000) count = 4;
        else if (n >= 100) count = 3;
        else if (n >= 10) count = 2;
        else count = 1;
    } else {
        if (n <= -1000000000) count = 10;
        else if (n <= -100000000) count = 9;
        else if (n <= -10000000) count = 8;
        else if (n <= -1000000) count = 7;
        else if (n <= -100000) count = 6;
        else if (n <= -10000) count = 5;
        else if (n <= -1000) count = 4;
        else if (n <= -100) count = 3;
        else if (n <= -10) count = 2;
        else count = 1;
    }

    static const int32_t divisors[10] = {
        1000000000, 100000000, 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1,
    };

    const int start = 10 - count;
    int i = 0;
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const vint32m1_t vdivs = __riscv_vle32_v_i32m1((const int32_t *)(divisors + start + i), vl);
        const vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        const vint32m1_t q = __riscv_vdiv_vv_i32m1(vn, vdivs, vl);
        const vint32m1_t digit = __riscv_vrem_vx_i32m1(q, 10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), digit, vl);
        i += (int)vl;
    }

    return count;
}
