/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3086
 * Dataset record id: teacher::codenet_7486e12ddc938f3a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7486e12ddc938f3a_simple_seed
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
void clearCnt(int *cnt, int max, int channels) {
    for (int idx = 0; idx < max * max; ++idx) {
        cnt[idx * channels] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clearCnt(int *cnt, int max, int channels)
{
    int total = max * max;
    if (total <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)channels * (ptrdiff_t)sizeof(int);

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        int32_t *base = (int32_t *)cnt + (ptrdiff_t)idx * (ptrdiff_t)channels;
        __riscv_vsse32_v_i32m1(base, stride_bytes, vz, vl);
        idx += (int)vl;
    }
}
