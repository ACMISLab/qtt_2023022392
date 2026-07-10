/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7193
 * Dataset record id: teacher::codenet_aa2e91343af0a774_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa2e91343af0a774_simple_seed
 * split: val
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
int find_start(const char *tile, int h, int w, int *start_i, int *start_j) {
    int found = 0;
    *start_i = -1;
    *start_j = -1;
    for (int k = 0; k < h * w; ++k) {
        if (!found && tile[k] == '@') {
            *start_i = k / w;
            *start_j = k % w;
            found = 1;
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_start(const char *tile, int h, int w, int *start_i, int *start_j)
{
    *start_i = -1;
    *start_j = -1;

    int n = h * w;
    if (n <= 0) {
        return 0;
    }

    int k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - k));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(tile + k), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            int idx = k + (int)first;
            *start_i = idx / w;
            *start_j = idx % w;
            return 1;
        }
        k += (int)vl;
    }

    return 0;
}
