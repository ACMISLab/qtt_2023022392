/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0847
 * Dataset record id: teacher::codenet_140087d98c63bc43_simple_seed::grounded_direct_v1
 * sample_id: codenet_140087d98c63bc43_simple_seed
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
int find_digit_time_simple(const char *grid, int n, int ying, const int *used) {
    if (ying < 0 || ying > 9 || used[ying] == 0) return -1;
    for (int i = 0; i < n; ++i) {
        if (grid[i] - '0' == ying) return i;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_digit_time_simple(const char *grid, int n, int ying, const int *used)
{
    if (ying < 0 || ying > 9 || used[ying] == 0)
        return -1;

    const uint8_t target = (uint8_t)(ying + (int)'0');

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(grid + i), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);

        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            return i + (int)pos;
        }

        i += (int)vl;
    }

    return -1;
}
