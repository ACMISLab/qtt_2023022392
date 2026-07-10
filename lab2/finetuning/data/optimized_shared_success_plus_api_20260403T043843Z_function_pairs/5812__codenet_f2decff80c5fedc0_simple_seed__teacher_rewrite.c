/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5812
 * Dataset record id: teacher::codenet_f2decff80c5fedc0_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2decff80c5fedc0_simple_seed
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
void format_simple(int max_n, int max_ans, const unsigned int *seq, unsigned char *memo, int *dp) {
    int total = max_n * max_ans;
    for (int k = 0; k < total; ++k) {
        memo[k] = 0;
        dp[k] = 0;
    }
    if (max_n > 0 && max_ans > 0 && seq && seq[0] < (unsigned int)max_ans) {
        memo[(int)seq[0]] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void format_simple(int max_n, int max_ans, const unsigned int *seq, unsigned char *memo, int *dp)
{
    int total = max_n * max_ans;

    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(memo + i, vz, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(dp + i), vz, vl);
            i += (int)vl;
        }
    }

    if (max_n > 0 && max_ans > 0 && seq && seq[0] < (unsigned int)max_ans) {
        memo[(int)seq[0]] = 1;
    }
}
