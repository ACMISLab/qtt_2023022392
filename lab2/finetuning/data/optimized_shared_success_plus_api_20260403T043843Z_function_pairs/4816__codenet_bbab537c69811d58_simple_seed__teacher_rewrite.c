/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4816
 * Dataset record id: teacher::codenet_bbab537c69811d58_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbab537c69811d58_simple_seed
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
int process(int n, int l, int *hole) {
    for (int i = 0; i < 10; ++i) {
        hole[i] = 0;
    }
    int total = 0;
    for (int i = 0; i < l; ++i) {
        int t = n % 10;
        t = (t + 10) % 10;
        hole[t] = hole[t] + 1;
        n = n / 10;
        total = total + 1;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process(int n, int l, int *hole)
{
    for (int idx = 0; idx < 10; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)hole + idx, vz, vl);
        idx += (int)vl;
    }

    int total = 0;
    if (l > 0) {
        total = l;

        int i = 0;
        while (i < l && n != 0) {
            int t = n % 10;
            if (t < 0) t += 10;
            hole[t] += 1;
            n /= 10;
            i += 1;
        }

        if (i < l) {
            hole[0] += (l - i);
        }
    }

    return total;
}
