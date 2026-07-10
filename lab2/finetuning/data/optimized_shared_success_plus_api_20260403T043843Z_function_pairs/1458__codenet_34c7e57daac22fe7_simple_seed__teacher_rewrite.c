/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1458
 * Dataset record id: teacher::codenet_34c7e57daac22fe7_simple_seed::grounded_direct_v1
 * sample_id: codenet_34c7e57daac22fe7_simple_seed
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
void insert_sorted_unique_int(int *restrict v, int *restrict n, int capacity, int s) {
    int len = *n;
    if (len < 0 || len >= capacity) {
        return;
    }

    int first_hit = len;
    int hit_is_greater = 0;

    for (int i = 0; i < len; ++i) {
        int eq = (v[i] == s);
        int gt = (v[i] > s);
        int hit = eq | gt;
        int take = (first_hit == len) & hit;
        first_hit = take ? i : first_hit;
        hit_is_greater = take ? gt : hit_is_greater;
    }

    if (first_hit < len && !hit_is_greater) {
        return;
    }

    int pos = (first_hit < len) ? first_hit : len;
    for (int i = len; i > pos; --i) {
        v[i] = v[i - 1];
    }
    v[pos] = s;
    *n = len + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insert_sorted_unique_int(int *restrict v, int *restrict n, int capacity, int s)
{
    int len = *n;
    if (len < 0 || len >= capacity) {
        return;
    }

    int pos = len;
    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t data = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(data, s, vl);
        long first = __riscv_vfirst_m_b32(ge, vl);
        if (first >= 0) {
            pos = i + (int)first;
            break;
        }
        i += (int)vl;
    }

    if (pos < len && v[pos] == s) {
        return;
    }

    int count = len - pos;
    for (int remaining = count; remaining > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        int chunk = (int)vl;
        int start = pos + remaining - chunk;
        vint32m1_t data = __riscv_vle32_v_i32m1((const int32_t *)(v + start), vl);
        __riscv_vse32_v_i32m1((int32_t *)(v + start + 1), data, vl);
        remaining -= chunk;
    }

    v[pos] = s;
    *n = len + 1;
}
