/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6715
 * Dataset record id: teacher::codenet_32469648f8d8731b_simple_seed::grounded_direct_v1
 * sample_id: codenet_32469648f8d8731b_simple_seed
 * split: val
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
int has_run_len_at_least3(const int *restrict ts, int W, int y, int x0, int c) {
    int cnt = 0;
    const int row_base = y * W;
    for (int x = x0; x < W && ts[row_base + x] == c; ++x) {
        ++cnt;
    }
    return cnt >= 3;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_run_len_at_least3(const int *restrict ts, int W, int y, int x0, int c) {
    const int remaining = W - x0;
    if (remaining < 3) {
        return 0;
    }

    const int row_base = y * W;
    const int32_t *p = (const int32_t *)(const void *)(ts + row_base + x0);

    const size_t vl = __riscv_vsetvl_e32m1(3);
    const vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
    const vbool32_t mmis = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)c, vl);
    return __riscv_vfirst_m_b32(mmis, vl) < 0;
}
