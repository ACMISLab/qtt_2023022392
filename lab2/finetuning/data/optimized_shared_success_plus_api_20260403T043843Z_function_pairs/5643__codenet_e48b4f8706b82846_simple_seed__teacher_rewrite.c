/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5643
 * Dataset record id: teacher::codenet_e48b4f8706b82846_simple_seed::grounded_direct_v1
 * sample_id: codenet_e48b4f8706b82846_simple_seed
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
int Counter(const int *restrict fld, int width, int y, int x) {
    int cnt = 0;
    int t = fld[y * width + x];
    for (; x < 5 && fld[y * width + x] == t; ++x) {
        ++cnt;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Counter(const int *restrict fld, int width, int y, int x)
{
    int cnt = 0;
    int t = fld[y * width + x];

    const int *row = fld + y * width;
    int cur = x;

    while (cur < 5) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - cur));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + cur), vl);
        vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(v, t, vl);

        long pos = __riscv_vfirst_m_b32(mismatch, vl);
        if (pos >= 0) {
            cnt += (int)pos;
            return cnt;
        }

        cnt += (int)vl;
        cur += (int)vl;
    }

    return cnt;
}
