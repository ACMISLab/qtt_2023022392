/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7060
 * Dataset record id: teacher::codenet_bcb1f5274c200a1e_simple_seed::grounded_direct_v1
 * sample_id: codenet_bcb1f5274c200a1e_simple_seed
 * split: val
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
int find_source_cell(int n, int m, int M, const char *ti, int *isu)
{
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= m; ++j) {
            int idx = i * M + j;
            if (ti[idx] == 'S') {
                isu[idx] = 0;
                return idx;
            }
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stdint.h>

int find_source_cell(int n, int m, int M, const char *ti, int *isu)
{
    for (int i = 1; i <= n; ++i) {
        int base_idx = i * M + 1;
        const uint8_t *row = (const uint8_t *)(const void *)(ti + base_idx);

        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(m - j));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row + j, vl);
            vbool8_t ms = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);
            long pos = __riscv_vfirst_m_b8(ms, vl);
            if (pos >= 0) {
                int idx = base_idx + j + (int)pos;
                isu[idx] = 0;
                return idx;
            }
            j += (int)vl;
        }
    }

    return -1;
}
