/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0649
 * Dataset record id: teacher::codenet_04c68f6be1cebec6_simple_seed::grounded_direct_v1
 * sample_id: codenet_04c68f6be1cebec6_simple_seed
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
int process_start_positions(const int *map, int h, int w, int start) {
    int queued = 0;
    int total = h * w;
    for (int idx = 0; idx < total; ++idx) {
        if (map[idx] == start) {
            ++queued;
        }
    }

    int processed = 0;
    while (queued > 0) {
        --queued;
        ++processed;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_start_positions(const int *map, int h, int w, int start) {
    int total = h * w;
    if (total <= 0) return 0;

    const int32_t *p = (const int32_t *)map;
    int queued = 0;
    int idx = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    for (; idx + (int)vlmax <= total; idx += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)start, vl);
        queued += (int)__riscv_vcpop_m_b32(m, vl);
    }

    for (; idx < total; ++idx) {
        queued += (p[idx] == start);
    }

    return queued;
}
