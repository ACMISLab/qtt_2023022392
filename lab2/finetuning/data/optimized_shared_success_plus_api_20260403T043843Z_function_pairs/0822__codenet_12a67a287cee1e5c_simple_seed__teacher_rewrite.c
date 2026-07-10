/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0822
 * Dataset record id: teacher::codenet_12a67a287cee1e5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_12a67a287cee1e5c_simple_seed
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
int mark_equal_windows(const int *row_vals, int cols, int range, unsigned char *can_delete) {
    int hits = 0;
    if (range <= 0 || range > cols) {
        return 0;
    }
    for (int col = 0; col <= cols - range; ++col) {
        int same = 1;
        int base = row_vals[col];
        for (int i = col + 1; i < col + range; ++i) {
            same &= (row_vals[i] == base);
        }
        can_delete[col] = (unsigned char)same;
        hits += same;
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_equal_windows(const int *row_vals, int cols, int range, unsigned char *can_delete)
{
    int hits = 0;
    if (range <= 0 || range > cols) {
        return 0;
    }

    const int last_col = cols - range;
    for (int col = 0; col <= last_col; ++col) {
        int same = 1;
        const int32_t base32 = (int32_t)row_vals[col];

        int remaining = range - 1;
        const int32_t *p = (const int32_t *)(row_vals + col + 1);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, base32, vl);
            unsigned long cnt = __riscv_vcpop_m_b32(meq, vl);
            if ((size_t)cnt != vl) {
                same = 0;
                break;
            }

            p += vl;
            remaining -= (int)vl;
        }

        can_delete[col] = (unsigned char)same;
        hits += same;
    }

    return hits;
}
