/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1868
 * Dataset record id: teacher::codenet_42cf250146c348ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_42cf250146c348ef_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int calc(int x, int n, int *out) {
    int i = 0;
    while (i < n) {
        int d = 0;
        if (x > 0) {
            d = x % 10;
            x /= 10;
        }
        *(out + (n - 1 - i)) = d;
        ++i;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int x, int n, int *out)
{
    if (n <= 0) {
        return n;
    }

    int remaining = n;
    int *p = out + (n - 1);

    while (remaining > 0 && x > 0) {
        int d = x % 10;
        x /= 10;
        *p-- = d;
        --remaining;
    }

    for (int i = 0; i < remaining; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + i, vzero, vl);
        i += (int)vl;
    }

    return n;
}
