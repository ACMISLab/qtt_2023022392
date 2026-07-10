/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0789
 * Dataset record id: teacher::codenet_1043dca15f176463_simple_seed::grounded_direct_v1
 * sample_id: codenet_1043dca15f176463_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int find_goal_index(const char *city, int width, int height, char goal) {
    int idx = 0;
    int total = width * height;
    while (idx < total) {
        if (city[idx] == goal) {
            return idx;
        }
        ++idx;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_goal_index(const char *city, int width, int height, char goal)
{
    int total = width * height;
    if (total <= 0) return -1;

    const uint8_t *p = (const uint8_t *)city;
    uint8_t g = (uint8_t)goal;

    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + (size_t)idx, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, g, vl);
        size_t pos = (size_t)__riscv_vfirst_m_b8(m, vl);
        if (pos != (size_t)-1) return idx + (int)pos;
        idx += (int)vl;
    }

    return -1;
}
