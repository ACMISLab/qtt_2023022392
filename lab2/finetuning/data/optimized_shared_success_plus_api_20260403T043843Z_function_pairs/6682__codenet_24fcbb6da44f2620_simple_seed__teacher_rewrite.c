/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6682
 * Dataset record id: teacher::codenet_24fcbb6da44f2620_simple_seed::grounded_direct_v1
 * sample_id: codenet_24fcbb6da44f2620_simple_seed
 * split: val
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
int solve(int n, int p, int *pepole) {
    if (n <= 0 || p <= 0 || pepole == 0) {
        return -1;
    }
    int ans = -1;
    for (int i = 0; i < n; i++) {
        pepole[i] = 0;
    }
    int check = 0;
    while (check < n) {
        int value = pepole[check];
        value = value + p;
        pepole[check] = value;
        ans += (value > 0);
        check++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, int p, int *pepole)
{
    if (n <= 0 || p <= 0 || pepole == 0) {
        return -1;
    }

    int32_t *base = (int32_t *)pepole;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vp = __riscv_vmv_v_x_i32m1((int32_t)p, vl);
        __riscv_vse32_v_i32m1(base + i, vp, vl);
        i += (int)vl;
    }

    return n - 1;
}
