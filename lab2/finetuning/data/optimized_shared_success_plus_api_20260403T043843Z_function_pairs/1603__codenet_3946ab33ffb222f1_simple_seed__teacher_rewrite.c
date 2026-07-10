/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1603
 * Dataset record id: teacher::codenet_3946ab33ffb222f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_3946ab33ffb222f1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int locate_value_and_fetch(const int *field, const int *d, int rows, int cols, int *c, int pos[2]) {
    int idx = 0;
    int total = rows * cols;
    int ret = -1;
    while (idx < total) {
        if (field[idx] == *c) {
            ret = d[idx];
            pos[0] = idx / cols;
            pos[1] = idx % cols;
            (*c)++;
            break;
        }
        idx++;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_value_and_fetch(const int *field, const int *d, int rows, int cols, int *c, int pos[2]) {
    int idx = 0;
    int total = rows * cols;
    int ret = -1;
    int target = *c;

    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vfield = __riscv_vle32_v_i32m1((const int32_t *)(field + idx), vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vfield, target, vl);
        long lane = __riscv_vfirst_m_b32(m, vl);
        if (lane >= 0) {
            int found_idx = idx + (int)lane;
            ret = d[found_idx];
            pos[0] = found_idx / cols;
            pos[1] = found_idx % cols;
            *c = target + 1;
            return ret;
        }

        idx += (int)vl;
    }

    return ret;
}
