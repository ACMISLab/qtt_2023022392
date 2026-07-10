/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0627
 * Dataset record id: teacher::codenet_02255cf251cc975d_simple_seed::grounded_direct_v1
 * sample_id: codenet_02255cf251cc975d_simple_seed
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
int simple_seed_score_row(const int *restrict row) {
    int ret = 0;
    for (int j = 0; j < 3; ++j) {
        const int v = row[j];
        int len = 1;
        int active = 1;
        for (int k = j + 1; k < 5; ++k) {
            const int same = (v == row[k]);
            len += active & same;
            active &= same;
        }
        ret += (len >= 3) ? (v * len) : 0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score_row(const int *restrict row)
{
    const size_t vl = __riscv_vsetvl_e32m2(5);
    const vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)row, vl);

    int ret = 0;
    for (int j = 0; j < 3; ++j) {
        const int32_t v = (int32_t)row[j];
        const size_t tail = (size_t)(5 - j);
        const size_t vlt = __riscv_vsetvl_e32m2(tail);
        const vint32m2_t vtail = __riscv_vslidedown_vx_i32m2(vrow, (size_t)j, vlt);
        const vbool16_t mismatch = __riscv_vmsne_vx_i32m2_b16(vtail, v, vlt);
        const long first_mismatch = __riscv_vfirst_m_b16(mismatch, vlt);
        int len = (first_mismatch < 0) ? (int)vlt : (int)first_mismatch;
        if (len < 1) len = 1;
        if (len >= 3) ret += (int)(v * (int32_t)len);
    }
    return ret;
}
