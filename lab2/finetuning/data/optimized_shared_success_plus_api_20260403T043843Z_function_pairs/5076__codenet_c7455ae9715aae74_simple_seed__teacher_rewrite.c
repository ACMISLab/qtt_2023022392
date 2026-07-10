/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5076
 * Dataset record id: teacher::codenet_c7455ae9715aae74_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7455ae9715aae74_simple_seed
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
int find_value_index(const int *in, int rows, int cols, int s) {
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        if (in[idx] == s) {
            return idx;
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_value_index(const int *in, int rows, int cols, int s)
{
    int total = rows * cols;
    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(in + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)s, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) return idx + (int)first;
        idx += (int)vl;
    }
    return -1;
}
