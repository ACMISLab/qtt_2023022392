/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1912
 * Dataset record id: teacher::codenet_4476ddb3c79b1220_simple_seed::grounded_direct_v1
 * sample_id: codenet_4476ddb3c79b1220_simple_seed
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
int clear_run_and_score(int *c, int i2, int max_ct, int n2) {
    if (max_ct >= 3 && n2 != 0) {
        int start = i2 - max_ct + 1;
        for (int i = start; i <= i2; ++i) {
            int v = c[i];
            c[i] = (v != 0) ? 0 : v;
        }
        return max_ct * n2;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_run_and_score(int *c, int i2, int max_ct, int n2)
{
    if (max_ct >= 3 && n2 != 0) {
        int start = i2 - max_ct + 1;
        int i = 0;
        int32_t *base = (int32_t *)(c + start);
        while (i < max_ct) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_ct - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(base + i, vz, vl);
            i += (int)vl;
        }
        return max_ct * n2;
    }
    return 0;
}
