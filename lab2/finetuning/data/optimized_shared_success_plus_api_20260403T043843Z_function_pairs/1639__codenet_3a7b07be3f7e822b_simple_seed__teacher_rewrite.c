/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1639
 * Dataset record id: teacher::codenet_3a7b07be3f7e822b_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a7b07be3f7e822b_simple_seed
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
int find_first_at(const char *c, unsigned char *visited, int H, int W, int *queued_pos) {
    int n = H * W;
    for (int idx = 0; idx < n; ++idx) {
        if (c[idx] == '@') {
            visited[idx] = 1;
            queued_pos[0] = idx;
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_first_at(const char *c, unsigned char *visited, int H, int W, int *queued_pos)
{
    int n = H * W;
    int idx = 0;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
        vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(c + idx), vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'@', vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            int pos = idx + (int)first;
            visited[pos] = 1;
            queued_pos[0] = pos;
            return 1;
        }
        idx += (int)vl;
    }

    return 0;
}
