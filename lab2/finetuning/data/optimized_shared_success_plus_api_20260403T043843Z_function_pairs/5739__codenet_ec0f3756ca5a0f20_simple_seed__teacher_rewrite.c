/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5739
 * Dataset record id: teacher::codenet_ec0f3756ca5a0f20_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec0f3756ca5a0f20_simple_seed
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
int grid_step_distance(const char *loc, int w, int start, int end)
{
    int tr = end / w;
    int tc = end - tr * w;
    int cur = start;
    int dist = 0;
    while (cur != end) {
        int r = cur / w;
        int c = cur - r * w;
        if (loc[cur] == 'X') {
            return -1;
        }
        if (r != tr) {
            cur += (tr > r) ? w : -w;
        } else {
            cur += (tc > c) ? 1 : -1;
        }
        ++dist;
    }
    if (loc[end] == 'X') {
        return -1;
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_step_distance(const char *loc, int w, int start, int end)
{
    int tr = end / w;
    int tc = end - tr * w;
    int sr = start / w;
    int sc = start - sr * w;

    int dr = tr - sr;
    int dc = tc - sc;

    int steps_v = (dr >= 0) ? dr : -dr;
    int steps_h = (dc >= 0) ? dc : -dc;

    int delta_v = (dr > 0) ? w : -w;
    int delta_h = (dc > 0) ? 1 : -1;

    int cur = start;
    int rem = steps_v;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
        vint8m1_t v = __riscv_vlse8_v_i8m1((const int8_t *)(loc + cur),
                                           (ptrdiff_t)delta_v, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'X', vl);
        if (__riscv_vcpop_m_b8(m, vl) != 0) {
            return -1;
        }
        cur += (int)vl * delta_v;
        rem -= (int)vl;
    }

    cur = start + steps_v * delta_v;
    rem = steps_h;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
        vint8m1_t v = __riscv_vlse8_v_i8m1((const int8_t *)(loc + cur),
                                           (ptrdiff_t)delta_h, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'X', vl);
        if (__riscv_vcpop_m_b8(m, vl) != 0) {
            return -1;
        }
        cur += (int)vl * delta_h;
        rem -= (int)vl;
    }

    if (loc[end] == 'X') {
        return -1;
    }
    return steps_v + steps_h;
}
