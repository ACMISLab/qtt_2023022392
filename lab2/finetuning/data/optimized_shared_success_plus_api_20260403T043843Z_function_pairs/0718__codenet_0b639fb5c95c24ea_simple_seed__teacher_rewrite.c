/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0718
 * Dataset record id: teacher::codenet_0b639fb5c95c24ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b639fb5c95c24ea_simple_seed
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
int zero_run_and_accumulate(int *row, int j, int len) {
    int ret = 0;
    if (len >= 3) {
        ret += row[j] * len;
        for (int k = j; k < j + len; ++k) {
            row[k] = 0;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int zero_run_and_accumulate(int *row, int j, int len)
{
    int ret = 0;
    if (len >= 3) {
        int32_t *base = (int32_t *)row + j;
        ret += (int)(base[0] * (int32_t)len);

        int done = 0;
        while (done < len) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(len - done));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(base + done, vz, vl);
            done += (int)vl;
        }
    }
    return ret;
}
