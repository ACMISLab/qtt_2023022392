/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0768
 * Dataset record id: teacher::codenet_0f514b9637f50205_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f514b9637f50205_simple_seed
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
int simple_grid_steps(const char *map, int len, int start, int target) {
    int pos = start;
    int step = 0;
    if (start < 0 || target < 0 || start >= len || target >= len || map[start] == 'X' || map[target] == 'X') return -1;
    while (pos != target) {
        if (map[pos] == 'X') return -1;
        if (pos < target) {
            pos++;
        } else {
            pos--;
        }
        step++;
    }
    return step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

int simple_grid_steps(const char *map, int len, int start, int target)
{
    if (start < 0 || target < 0 || start >= len || target >= len) return -1;
    if (map[start] == 'X' || map[target] == 'X') return -1;
    if (start == target) return 0;

    int lo = (start < target) ? start : target;
    int hi = (start < target) ? target : start;

    const unsigned char *p = (const unsigned char *)map + lo;
    int remaining = hi - lo + 1;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    vbool8_t any_x = __riscv_vmseq_vx_u8m1_b8(vzero, 1, vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (unsigned char)'X', vl);
        any_x = __riscv_vmor_mm_b8(any_x, m, vl);
        p += vl;
        remaining -= (int)vl;
    }

    if (__riscv_vcpop_m_b8(any_x, vlmax) != 0) return -1;
    return (start < target) ? (target - start) : (start - target);
}
